"""LoRA training of the reranker on hard negatives. The heavy imports are inside the functions, so the tests need no GPU."""

from __future__ import annotations

import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple

from finetuning.data import _contains, _says_the_same
from finetuning.telemetry import Run

CONFIG: Dict[str, Any] = {
    "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "max_length": 512,
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_modules": ["query", "value"],
    "learning_rate": 2e-4,
    "epochs": 4,
    "batch_size": 32,
    "negatives": 7,
    "warmup_share": 0.1,
}


def rerank_rows(questions: Sequence[Mapping[str, Any]], forbidden: Sequence[str]) -> List[Dict[str, Any]]:
    """For each question the pieces that prove the answer, and the best ones that the search found but that do not."""
    rows = []
    for question in questions:
        quotes = [quote for part in question["quotes"].values() for quote in part]
        proves = lambda text: any(_contains(text, quote) for quote in quotes)  # noqa: E731
        allowed = [text for text in question["chunks"] if not any(_contains(text, quote) for quote in forbidden)]
        found = [text for text in allowed if proves(text)]
        missed = [
            text for text in question["source_chunks"] if proves(text) and not any(_contains(text, quote) for quote in forbidden)
        ]
        negatives = [text for text in allowed if not proves(text) and not any(_says_the_same(text, quote) for quote in quotes)]
        positives = found or missed[:1]
        if positives and negatives:
            rows.append(
                {
                    "id": question["id"],
                    "side": question["side"],
                    "question": question["question"],
                    "positives": positives,
                    "negatives": negatives,
                    "found": bool(found),
                }
            )
    return rows


def batches(rows: Sequence[Mapping[str, Any]], size: int, negatives: int, seed: int) -> Iterator[List[Tuple[str, str, float]]]:
    """Mixed batches of question, piece and label. A question and its hard negatives stay together."""
    rng = random.Random(seed)
    order = list(rows)
    rng.shuffle(order)
    batch: List[Tuple[str, str, float]] = []
    for row in order:
        batch.append((row["question"], rng.choice(row["positives"]), 1.0))
        batch += [(row["question"], text, 0.0) for text in row["negatives"][:negatives]]
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def mean_reciprocal_rank(ranked: Sequence[Sequence[Tuple[float, bool]]]) -> float:
    total = 0.0
    for candidates in ranked:
        order = sorted(candidates, key=lambda item: -item[0])
        total += next((1 / rank for rank, (_, right) in enumerate(order, start=1) if right), 0.0)
    return total / len(ranked) if ranked else 0.0


# --- from here on, a GPU is needed ---


def train(run: Run, config: Dict[str, Any], rows: Sequence[Dict[str, Any]], seed: int) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(seed)
    folder = Path(snapshot_download(config["model"], revision=config["revision"], allow_patterns=["*.json", "*.txt", "model.safetensors"]))
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).cuda()
    model = get_peft_model(
        model,
        LoraConfig(
            r=config["rank"],
            lora_alpha=config["alpha"],
            lora_dropout=config["dropout"],
            target_modules=config["target_modules"],
            modules_to_save=["classifier"],
        ),
    )
    training = [row for row in rows if row["side"] == "train"]
    validation = [row for row in rows if row["side"] == "validation" and row["found"]]

    def score(pairs: Sequence[Tuple[str, str]]) -> "torch.Tensor":
        batch = tokenizer(
            [question for question, _ in pairs], [text for _, text in pairs],
            truncation="only_second", max_length=config["max_length"], padding=True, return_tensors="pt",
        ).to("cuda")  # fmt: skip
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**batch).logits.squeeze(-1).float()

    def validate(epoch: int) -> float:
        model.eval()
        ranked, details = [], []
        with torch.no_grad():
            for row in validation:
                texts = [(text, True) for text in row["positives"]] + [(text, False) for text in row["negatives"]]
                values = score([(row["question"], text) for text, _ in texts]).tolist()
                ranked.append([(value, right) for value, (_, right) in zip(values, texts)])
                details.append({"id": row["id"], "scores": [[round(v, 3), right] for v, right in ranked[-1]]})
        model.train()
        mrr = round(mean_reciprocal_rank(ranked), 4)
        run.evaluation("validation", {"mrr": mrr, "questions": len(ranked)}, details, epoch=epoch)
        print(f"validation, epoch {epoch}: MRR {mrr} on {len(ranked)} questions")
        return mrr

    plan = [list(batches(training, config["batch_size"], config["negatives"], seed * 100 + e)) for e in range(config["epochs"])]
    steps = sum(map(len, plan))
    run.plan(steps)
    parameters = [p for p in model.parameters() if p.requires_grad]
    run.event("model_loaded", trainable_parameters=sum(p.numel() for p in parameters), training_questions=len(training))
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=0.01)
    schedule = get_cosine_schedule_with_warmup(optimizer, int(steps * config["warmup_share"]), steps)
    history, number = [validate(0)], 0
    for epoch, epoch_batches in enumerate(plan, start=1):
        for batch in epoch_batches:
            number += 1
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            labels = torch.tensor([label for *_, label in batch], device="cuda")
            loss = torch.nn.functional.binary_cross_entropy_with_logits(score([(q, t) for q, t, _ in batch]), labels)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            rate = schedule.get_last_lr()[0]
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            fine = run.step(
                number, epoch=epoch, loss=float(loss), grad_norm=float(norm), learning_rate=rate, pairs=len(batch),
                seconds=round(time.perf_counter() - begin, 3), gpu_memory_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
            )  # fmt: skip
            if not fine:
                raise RuntimeError("The loss is not a number.")
        history.append(validate(epoch))
        if history[-1] == max(history):
            model.save_pretrained(run.folder / "adapter")
            best = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    run.result = {"validation_mrr": history, "best_epoch": history.index(max(history))}
    if run.result["best_epoch"]:
        model.load_state_dict(best)
        merged = model.merge_and_unload()
        merged.save_pretrained(run.folder / "model")
        # The app uses an older library, so it gets the original settings and tokenizer files. Only the weights are new.
        for file in folder.iterdir():
            if file.suffix in (".json", ".txt"):
                shutil.copyfile(file, run.folder / "model" / file.name)
        run.outputs = {"adapter": "adapter", "model": "model"}
