"""QLoRA training of the evidence grader. The heavy imports are inside the functions, so the tests need no GPU."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Sequence

from finetuning.grading import LABELS, compare, grade_evidence, make_prompt, rule_grade, scores
from finetuning.telemetry import Run, read_lines

CONFIG: Dict[str, Any] = {
    "model": "ibm-granite/granite-4.0-1b",  # Apache-2.0, 1.6 billion parameters
    "revision": "6a7381ba1f54d684ff508d991aeb7dc580157103",
    "max_length": 2048,
    "quantization": "nf4, double",
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_modules": "all-linear",
    "learning_rate": 2e-4,
    "epochs": 2,
    "examples_per_update": 8,
    "warmup_share": 0.1,
    "weight_decay": 0.01,
}
SAVE_EVERY = 25  # updates; a paused or crashed run loses at most this much


def training_environment(home: Path) -> Dict[str, str]:
    """Must be set before the libraries are imported."""
    return {
        "USE_HUB_KERNELS": "NO",  # or transformers downloads code from the Hub when a model loads
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HOME": str(home / "hf"),
        "TMP": str(home / "tmp"),
        "TEMP": str(home / "tmp"),
        "TOKENIZERS_PARALLELISM": "false",
    }


def trainer_settings(config: Dict[str, Any], folder: Path, seed: int) -> Dict[str, Any]:
    return {
        "output_dir": str(folder / "checkpoints"),
        "num_train_epochs": config["epochs"],
        "per_device_train_batch_size": 1,  # more does not fit into 4 GB
        "gradient_accumulation_steps": config["examples_per_update"],
        "gradient_checkpointing": True,
        "learning_rate": config["learning_rate"],
        "lr_scheduler_type": "cosine",
        "warmup_steps": config["warmup_share"],
        "weight_decay": config["weight_decay"],
        "max_length": config["max_length"],
        "bf16": True,
        "model_init_kwargs": {"dtype": "bfloat16", "revision": config["revision"]},
        "logging_steps": 1,
        "logging_first_step": True,
        "logging_nan_inf_filter": False,
        "report_to": "none",
        "save_strategy": "steps",
        "save_steps": SAVE_EVERY,
        "save_total_limit": 1,
        "seed": seed,
        "data_seed": seed,
    }


def best_epoch(history: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return max(history, key=lambda row: (row["macro_f1"], -row["loss_eval"]))


def overfits(history: Sequence[Dict[str, Any]]) -> bool:
    return len(history) > 1 and history[-1]["loss_eval"] > history[-2]["loss_eval"]


def check_lengths(lengths: Sequence[int], limit: int) -> None:
    too_long = [length for length in lengths if length > limit]
    if too_long:
        raise SystemExit(f"{len(too_long)} examples have more than {limit} tokens (up to {max(too_long)}) and would be cut.")


def dev_examples() -> List[Dict[str, Any]]:
    """The dev questions with the passages that the baseline really retrieved, and the grade of the current rule."""
    from app.evaluation.dataset import EVALS_DIR, load_questions

    saved = json.loads((EVALS_DIR / "runs" / "dev" / "baseline.json").read_text(encoding="utf-8"))
    return evaluation_examples(saved, load_questions("dev"))


def evaluation_examples(saved: Dict[str, Any], questions) -> List[Dict[str, Any]]:
    by_id, rows = {question.id: question for question in questions}, []
    for record in saved["records"]:
        if record["id"] not in by_id:  # rejected by a person
            continue
        question, quotes = by_id[record["id"]], defaultdict(list)
        for evidence in question.evidence:
            quotes[str(evidence.part)].append(evidence.quote)
        text = lambda item: saved["passages"][item["chunk"]]["text"]  # noqa: E731
        passages = [text(item) for item in record["retrieved"][:5]]
        in_use = [item for item in record["retrieved"][:5] if item["in_prompt"]]
        rows.append(
            {
                "id": question.id,
                "group": question.group,
                "type": question.type,
                "question": question.question,
                "quotes": dict(quotes),
                "passages": passages,
                "probs": [item["prob"] for item in record["retrieved"][:5]],
                "label": grade_evidence(quotes, passages),
                "passages_in_use": [text(item) for item in in_use],
                "label_in_use": grade_evidence(quotes, [text(item) for item in in_use]),
                "rule": rule_grade([item["prob"] for item in in_use]),
            }
        )
    return rows


def passages_in_use(examples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The same questions with only the passages above the relevance threshold, as the pipeline would show them to a grader."""
    return [{**example, "passages": example["passages_in_use"], "label": example["label_in_use"]} for example in examples]


# --- from here on, a GPU is needed ---


def serving_ids(tokenizer, example: Dict[str, Any]) -> List[int]:
    """The tokens that the model gets when it is used, up to the point where its reply begins."""
    message = [{"role": "user", "content": make_prompt(example["question"], example["passages"])}]
    return tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]


def label_tokens(tokenizer) -> Dict[str, int]:
    """The first token of each label. They differ, so one look at the model's next token is enough to grade."""
    tokens = {label: tokenizer.encode(label, add_special_tokens=False)[0] for label in LABELS}
    if len(set(tokens.values())) != len(LABELS):
        raise SystemExit("Two labels start with the same token, so the first token cannot tell them apart.")
    return tokens


@contextmanager
def exact_scores(model):
    """Calculates the last layer in 32 bits. In 16 bits, the scores are so coarse that two labels often tie."""
    import torch

    def in_32_bits(layer, inputs, _):
        parts = layer.weight.split(8192)  # the whole layer in 32 bits would need 600 MB
        return torch.cat([inputs[0].float() @ part.float().T for part in parts], dim=-1)

    hook = model.get_output_embeddings().register_forward_hook(in_32_bits)
    try:
        yield
    finally:
        hook.remove()


def grade(model, tokenizer, examples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    import torch

    tokens, rows = label_tokens(tokenizer), []
    for example in examples:
        ids = serving_ids(tokenizer, example)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        with torch.no_grad(), exact_scores(model):
            logits = model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1, use_cache=False).logits[0, -1]
        chances = logits.float().log_softmax(-1)
        found = {label: float(chances[token]) for label, token in tokens.items()}
        rows.append(
            {
                "id": example["id"],
                "group": example.get("group", example.get("question_id", example["id"])),
                "type": example.get("type"),
                "label": example["label"],
                "predicted": max(found, key=found.get),
                "log_chances": {label: round(value, 4) for label, value in found.items()},
                "tokens": len(ids),
                "ms": round((time.perf_counter() - begin) * 1000, 1),
            }
        )
    return rows


def evaluate(run: Run, model, tokenizer, name: str, examples: Sequence[Dict[str, Any]], epoch: float) -> Dict[str, Any]:
    import torch

    training = model.training
    model.eval()
    rows = grade(model, tokenizer, examples)
    model.train(training)
    torch.cuda.empty_cache()
    times = sorted(row["ms"] for row in rows)
    metrics = {
        **scores(rows),
        "loss_eval": round(-sum(row["log_chances"][row["label"]] for row in rows) / len(rows), 4),
        "median_ms": times[len(times) // 2],
    }
    run.evaluation(name, metrics, rows, epoch=epoch)
    print(f"{name}, epoch {epoch}: macro-F1 {metrics['macro_f1']}, accuracy {metrics['accuracy']}, loss {metrics['loss_eval']}")
    return {"epoch": epoch, **metrics, "rows": rows}


def quantization():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )


def load(config: Dict[str, Any], adapter: Path):
    """The saved grader as the app would load it, without the trainer."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
    model = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config["revision"], quantization_config=quantization(), dtype=torch.bfloat16, device_map={"": 0}
    )
    return PeftModel.from_pretrained(model, str(adapter), autocast_adapter_dtype=False).eval(), tokenizer  # 16 bits, as in training


def make_trainer(config: Dict[str, Any], train: Sequence[Dict[str, Any]], folder: Path, seed: int, callbacks=()):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    torch.cuda.set_per_process_memory_fraction(0.97)  # an error is better than the slow shared memory of Windows
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config["revision"])
    data = Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": make_prompt(example["question"], example["passages"])}],
                "completion": [{"role": "assistant", "content": example["label"]}],
            }
            for example in train
        ]
    )
    serving = [serving_ids(tokenizer, example) for example in train]
    check_lengths([len(ids) + 4 for ids in serving], config["max_length"])
    trainer = SFTTrainer(
        model=config["model"],
        args=SFTConfig(**trainer_settings(config, folder, seed)),
        train_dataset=data,
        processing_class=tokenizer,
        callbacks=list(callbacks),
        quantization_config=quantization(),
        peft_config=LoraConfig(
            r=config["rank"],
            lora_alpha=config["alpha"],
            lora_dropout=config["dropout"],
            target_modules=config["target_modules"],
            task_type="CAUSAL_LM",
        ),
    )
    first_tokens = label_tokens(tokenizer)
    for example, ids, row in zip(train, serving, trainer.train_dataset):
        if row["input_ids"][: len(ids)] != ids or row["input_ids"][len(ids)] != first_tokens[example["label"]]:
            raise SystemExit(f"{example['id']}: the model would see other tokens in training than in use.")
    return trainer, tokenizer


def make_callback(run: Run, finish_epoch):
    import torch
    from transformers import TrainerCallback

    class Telemetry(TrainerCallback):
        begin = 0.0

        def on_step_begin(self, args, state, control, **_):
            torch.cuda.reset_peak_memory_stats()
            self.begin = time.perf_counter()

        def on_log(self, args, state, control, logs=None, **_):
            if "loss" not in (logs or {}):
                return
            fine = run.step(
                state.global_step,
                epoch=round(state.epoch, 4),
                loss=float(logs["loss"]),
                learning_rate=float(logs["learning_rate"]),
                grad_norm=float(logs.get("grad_norm", 0)),
                accuracy=float(logs.get("mean_token_accuracy", 0)),
                entropy=float(logs.get("entropy", 0)),
                tokens=float(logs.get("num_tokens", 0)),
                seconds=round(time.perf_counter() - self.begin, 2),
                gpu_memory_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                gpu_memory_reserved_mib=round(torch.cuda.memory_reserved() / 2**20),
            )
            if not fine:
                control.should_training_stop = True

        def on_step_end(self, args, state, control, **_):
            if (run.folder / "PAUSE").exists():
                (run.folder / "PAUSE").unlink()
                run.event("paused", step=state.global_step)
                run.result = {"paused_at_step": state.global_step}
                control.should_save = control.should_training_stop = True

        def on_save(self, args, state, control, **_):
            run.event("checkpoint_saved", step=state.global_step)

        def on_epoch_end(self, args, state, control, **_):
            if "paused_at_step" not in run.result and finish_epoch(round(state.epoch)):
                control.should_training_stop = True

    return Telemetry()


def train(run: Run, config: Dict[str, Any], sets: Dict[str, List[Dict[str, Any]]], seed: int) -> None:
    """Trains one grader. The epoch with the best validation score is kept, and dev is only reported."""
    history: List[Dict[str, Any]] = []
    results: Dict[float, Dict[str, Any]] = {}

    def finish_epoch(epoch: int) -> bool:
        validation = evaluate(run, trainer.model, tokenizer, "validation", sets["validation"], epoch)
        results[epoch] = evaluate(run, trainer.model, tokenizer, "dev", sets["dev"], epoch)
        history.append({key: value for key, value in validation.items() if key != "rows"})
        if best_epoch(history)["epoch"] == epoch and epoch > 0:
            trainer.model.save_pretrained(run.folder / "adapter")
            run.event("adapter_saved", epoch=epoch)
        if overfits(history):
            run.event("overfitting", epoch=epoch, history=[(row["epoch"], row["loss_eval"]) for row in history])
            return True
        return False

    callback = make_callback(run, finish_epoch)
    trainer, tokenizer = make_trainer(config, sets["train"], run.folder, seed, [callback])
    updates = -(-len(sets["train"]) // config["examples_per_update"]) * config["epochs"]
    run.plan(updates)
    run.event("model_loaded", trainable_parameters=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad))
    if run.resumed:
        old = read_lines(run.folder / "evaluations.jsonl")
        history += [row for row in old if row["set"] == "validation"]
        predictions = read_lines(run.folder / "predictions.jsonl")
        for row in (row for row in old if row["set"] == "dev"):
            results[row["epoch"]] = {**row, "rows": [p for p in predictions if p["set"] == "dev" and p["epoch"] == row["epoch"]]}
        trainer.train(resume_from_checkpoint=True)
    else:
        finish_epoch(0)  # the new weights still add nothing, so this is the untuned model
        trainer.train()
    if "paused_at_step" in run.result:
        return
    best = best_epoch(history)["epoch"]
    untuned, tuned = results[0], results[best]
    run.outputs = {"adapter": "adapter" if best else None, "best_epoch": best}
    run.result = {
        "untuned_dev_macro_f1": untuned["macro_f1"],
        "tuned_dev_macro_f1": tuned["macro_f1"],
        "tuned_minus_untuned": compare(untuned["rows"], tuned["rows"]),
        "validation": [{key: row[key] for key in ("epoch", "macro_f1", "accuracy", "loss_eval")} for row in history],
    }


def set_environment(home: Path) -> None:
    os.environ.update(training_environment(home))
    (home / "tmp").mkdir(parents=True, exist_ok=True)
