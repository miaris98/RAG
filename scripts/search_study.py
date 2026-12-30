"""Measures possible changes of the search on the real passages and the dev questions, and writes a Markdown report.

  python scripts/search_study.py vectors    smaller vectors: memory against passages found (some minutes)
  python scripts/search_study.py weights    learned weights of the three searches (some minutes)
  python scripts/search_study.py bonuses    the bonus for new documents and high version numbers (about a minute)
  python scripts/search_study.py stability  typos, capitals and other forms of the same question (about half an hour)
  python scripts/search_study.py disagreements  hints about documents that state different values (some minutes)
  python scripts/search_study.py copies     where evidence is lost, and the last step against others (about 25 minutes)
  python scripts/search_study.py fetch      downloads the other models for the next three commands (about 1 GB)
  python scripts/search_study.py sparse     BM25 against two learned sparse models
  python scripts/search_study.py late       the reranker against a late-interaction model (ColBERT)
  python scripts/search_study.py embedders  the embedding model against four other small ones
  python scripts/search_study.py rerankers  six ways to run the reranker (needs onnxruntime, and TEI for --cpu and --gpu)

All but `fetch` need the real embedding model and reranker. No language model runs, and nothing in the app
changes: what is replaced, is replaced in this process only.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.evaluation import experiment  # noqa: E402
from app.evaluation.dataset import EVALS_DIR, load_corpus, load_questions  # noqa: E402

ROLES = {
    "A reader with the roles public and compliance": ["public", "compliance"],
    "Only the role public": ["public"],
    "Only the role compliance": ["compliance"],
}
# Fixed before the first run: which small vectors go through the whole search, and how many more are compared again
END_VARIANTS = (
    ("384 numbers, 8 bits", 1), ("384 numbers, 1 bit", 1), ("384 numbers, 1 bit", 4), ("first 128 numbers, float", 1),
    ("PCA to 128 numbers, float", 1), ("first 64 numbers, float", 1), ("PCA to 64 numbers, float", 1),
)
REPEATABLE = {"PYTHONHASHSEED": "0"}  # the search loops over sets
PYTORCH = {"RERANKER": "cross-encoder"}  # what "today" meant when these studies ran


def log(message: str) -> None:
    print(message, flush=True)


def save(name: str, text: str) -> int:
    path = EVALS_DIR / "reports" / name
    path.write_text(text, encoding="utf-8", newline="\n")
    log(text)
    log(f"Saved {path.relative_to(ROOT).as_posix()}")
    return 0


class RememberingReranker:
    """The variants mostly rerank the same pairs, and one pair always gets the same score."""

    def __init__(self, model):
        self._model, self._known = model, {}

    def predict(self, pairs):
        if missing := [pair for pair in dict.fromkeys(pairs) if pair not in self._known]:
            self._known.update(zip(missing, self._model.predict(missing)))
        return [self._known[pair] for pair in pairs]


def prepare() -> dict:
    """The app with its default settings, the real models and all passages."""
    version = experiment.load_version("baseline")
    experiment.apply_environment(version)
    experiment.use_real_models(EVALS_DIR / ".cache")
    experiment.index_corpus(version, load_corpus())
    return version


def vectors(args) -> int:
    version = prepare()
    import numpy as np

    from app.evaluation import vector_size
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import HybridRetrievalEngine, retrieval_engine

    index, questions = retrieval_engine._index, load_questions("dev")
    asked = vector_size.of_length_one(
        np.array([ModelRegistry.get_embeddings().embed_query(q.question) for q in questions], dtype=np.float32)
    )
    allowed = {}
    for who, roles in ROLES.items():
        ids = retrieval_engine._authorized_chunk_ids("default", roles)[0]
        allowed[who] = np.sort(np.array([index.rows[cid] for cid in ids]))
    result = vector_size.measure(index.vectors, asked, [q.group for q in questions], allowed)
    log("The small vectors are compared. Now the whole search.")

    small_vectors = vector_size.variants(index.vectors)
    ModelRegistry._reranker = RememberingReranker(ModelRegistry.get_reranker())
    original_search, original_index = HybridRetrievalEngine._similar_in_memory, experiment.index_corpus

    def whole_search(small=None, factor=1) -> dict:
        def similar(index, vector, ids, limit):
            question = vector_size.of_length_one(np.asarray(vector, dtype=np.float32))
            rows = np.sort(np.fromiter((index.rows[cid] for cid in ids), dtype=np.int64, count=len(ids)))
            best, scores = vector_size.search(small, index.vectors, question, rows, limit, factor)
            return {index.order[row]: float(score) for row, score in zip(best, scores)}

        HybridRetrievalEngine._similar_in_memory = staticmethod(similar) if small else staticmethod(original_search)
        run = experiment.run_version(version, questions, load_corpus(), answers=False, log=lambda _: None)
        records = [record for record in run["records"] if "hit" in record["scores"]]
        assert not any(record["scores"]["access_leak"] for record in run["records"])
        return {key: {r["id"]: r["scores"][key] for r in records} for key in vector_size.END_SCORES}

    experiment.index_corpus = lambda *_: None  # the passages are already there
    try:
        end = {"384 numbers, float (exact)": whole_search()}
        for name, factor in END_VARIANTS:
            log(f"{name}, x{factor}")
            again = f", x{factor} compared again" if factor > 1 else ""
            end[name + again] = whole_search(small_vectors[name], factor)
    finally:
        HybridRetrievalEngine._similar_in_memory = staticmethod(original_search)
        experiment.index_corpus = original_index
    return save("vector-size-dev.md", vector_size.vector_size_report(result, end, {q.id: q.group for q in questions}))


def weights(args) -> int:
    version = prepare()
    import numpy as np

    from app.agent.graph import _build_initial_state
    from app.agent.nodes import analyze_and_expand_query
    from app.config import settings
    from app.evaluation import fusion_weights
    from app.evaluation.scoring import score_retrieval
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.explain import SearchWatch
    from app.retrieval.hybrid import retrieval_engine

    ModelRegistry._reranker = RememberingReranker(ModelRegistry.get_reranker())
    questions = load_questions("dev")
    asked = [q for q in questions if q.expected == "answer" and q.evidence]
    states = []
    for question in asked:
        state = _build_initial_state(experiment._query_input(version, question))
        states.append({**state, **analyze_and_expand_query(state)})

    def search(number: int, weights, watch=None) -> list:
        """Evidence recall and MRR of the passages that the whole search returns."""
        found = retrieval_engine.retrieve(
            states[number]["expanded_queries"], top_k=experiment.TOP_K, user_roles=asked[number].user_roles,
            watch=watch, dense_weight=weights[0], sparse_weight=weights[1], graph_weight=weights[2],
        )
        scores = score_retrieval(asked[number], [chunk.parent_content for chunk in found], 1, experiment.TOP_K)
        return [scores["evidence_recall"], scores["mrr"]]

    cases, app = [], []
    for number, question in enumerate(asked):
        today = (states[number]["dense_weight"], states[number]["sparse_weight"], fusion_weights.USUAL[2])
        watch = SearchWatch()
        app.append(search(number, today, watch))
        parts = sorted({evidence.part for evidence in question.evidence})
        quotes = [[e.quote for e in question.evidence if e.part == part] for part in parts]
        case = fusion_weights.case_from_watch(question.id, question.group, watch, quotes, today)
        if [c.chunk_id for c in watch.pool] != [c.id for c in fusion_weights.fuse(case, today, settings.rrf_k)]:
            raise SystemExit(f"The copy of the fusion differs from the real search for {question.id}.")
        cases.append(case)
    log(f"The copy of the fusion gives the same passages as the real search for all {len(cases)} questions.")

    results, final, usual_k = fusion_weights.study(cases), {}, settings.rrf_k
    for setting in {setting for result in results.values() for setting in result["used"]}:
        settings.rrf_k = setting.k
        final[setting] = np.array([search(number, setting.weights) for number in range(len(asked))])
        log(f"The whole search with {setting}")
    settings.rrf_k = usual_k
    text = fusion_weights.fusion_report(results, cases, len(questions), np.array(app), final)
    return save("fusion-weights-dev.md", text)


def bonuses(args) -> int:
    version = prepare()
    from datetime import datetime, timezone

    from app.agent.graph import _build_initial_state
    from app.agent.nodes import analyze_and_expand_query
    from app.evaluation import bonus_study as study
    from app.evaluation import fusion_weights
    from app.retrieval.explain import SearchWatch
    from app.retrieval.hybrid import retrieval_engine

    documents = {document.source: study.About(document.updated_at, document.version) for document in load_corpus()}
    cases, about = {}, {}
    for split in ("dev", "latest"):
        cases[split] = []
        for question in (q for q in load_questions(split) if q.expected == "answer" and q.evidence):
            state = _build_initial_state(experiment._query_input(version, question))
            state.update(analyze_and_expand_query(state))
            weights, watch = (state["dense_weight"], state["sparse_weight"], fusion_weights.USUAL[2]), SearchWatch()
            retrieval_engine.retrieve(
                state["expanded_queries"], top_k=experiment.TOP_K, mode="hybrid_graph_rerank", user_roles=question.user_roles,
                watch=watch, dense_weight=weights[0], sparse_weight=weights[1], graph_weight=weights[2],
            )
            about.update({chunk.chunk_id: documents[chunk.source] for chunk in watch.fused})
            parts = sorted({evidence.part for evidence in question.evidence})
            quotes = [[e.quote for e in question.evidence if e.part == part] for part in parts]
            cases[split].append(fusion_weights.case_from_watch(question.id, question.group, watch, quotes, weights))
    today = datetime.now(timezone.utc)
    sets = [
        (name, cases[split], f"{date:%Y-%m-%d}", study.compare(cases[split], about, date.timestamp()))
        for name, split in (("The `dev` questions", "dev"), ("The questions about the newest edition", "latest"))
        for date in (today, study.BEST_CASE)
    ]
    for name, asked, date, result in sets:
        for way in list(study.WAYS)[:3]:
            log(f"{name}, {date}, {way}: other evidence for {study.changed_questions(asked, result, way)}")
    return save("bonuses-dev.md", study.bonus_report(sets))


def stability(args) -> int:
    version = prepare()
    import time

    from app.agent.graph import _build_initial_state
    from app.agent.nodes import analyze_and_expand_query
    from app.config import settings
    from app.evaluation import stability as study
    from app.evaluation.dataset import chunk_documents
    from app.evaluation.scoring import score_retrieval
    from app.retrieval import spelling
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.explain import SearchWatch
    from app.retrieval.hybrid import retrieval_engine
    from app.retrieval.reranker import tokenize_content_words

    ModelRegistry._reranker = RememberingReranker(ModelRegistry.get_reranker())
    questions, known, milliseconds = load_questions("dev"), {}, []
    vocabulary = retrieval_engine._index.vocabulary
    begin = time.perf_counter()
    vocabulary.near("password", 1)
    build_ms = (time.perf_counter() - begin) * 1000

    def corrected(queries, corrections):
        return [spelling.apply(query, corrections) for query in queries]

    # Each way says what is searched, and which question the reranker reads
    ways = {
        "no correction": None,
        "added, the reranker reads the original": lambda queries, corrections: (
            list(dict.fromkeys([*queries, *corrected(queries, corrections)])), queries[0]
        ),
        "added, the reranker reads the corrected question": lambda queries, corrections: (
            list(dict.fromkeys([*queries, *corrected(queries, corrections)])), corrected(queries, corrections)[0]
        ),
        "instead of the original": lambda queries, corrections: (
            corrected(queries, corrections), corrected(queries, corrections)[0]
        ),
    }

    def search(question, text: str, way: str) -> study.Found:
        """Asks as the app does. Without a correction, all ways are the same search."""
        if (question.id, text, way) in known:
            return known[question.id, text, way]
        state = _build_initial_state(experiment._query_input(version, question.model_copy(update={"question": text})))
        state.update(analyze_and_expand_query(state))
        settings.correct_typos = ways[way] is not None
        spelling.with_corrections = ways[way] or usual_way
        watch = SearchWatch()
        found = retrieval_engine.retrieve(
            state["expanded_queries"], top_k=experiment.TOP_K, user_roles=question.user_roles, watch=watch,
            dense_weight=state["dense_weight"], sparse_weight=state["sparse_weight"],
        )
        if settings.correct_typos:
            milliseconds.append(retrieval_engine.get_last_funnel()["substage_latencies_ms"]["spelling_ms"])
        scores = score_retrieval(question, [chunk.parent_content for chunk in found], 1, experiment.TOP_K)
        sections = tuple(chunk.parent_id or chunk.chunk_id for chunk in found)
        result = study.Found(sections, scores["evidence_recall"], scores["mrr"], watch.corrections)
        for other in [way] if watch.corrections else [name for name in ways if settings.correct_typos or name == way]:
            known[question.id, text, other] = result
        if len(known) % 100 < 4:
            log(f"{len(known)} searches known")
        return result

    usual_way, usual_setting = spelling.with_corrections, settings.correct_typos
    try:
        result = study.measure([q for q in questions if q.expected == "answer" and q.evidence], search, list(ways))
    finally:
        spelling.with_corrections, settings.correct_typos = usual_way, usual_setting
    documents = {name: [c.content for c in chunks] for name, chunks in chunk_documents(load_corpus()).items()}
    extra = {
        "passages": len(retrieval_engine._index.order), "words": len(vocabulary), "ms": milliseconds,
        "build_ms": build_ms,
        "held_out": study.words_of_new_documents(
            documents, lambda passages: spelling.Vocabulary(range(len(passages)), passages), tokenize_content_words
        ),
    }
    return save("question-stability-dev.md", study.stability_report(result, len(questions), study.SEEDS, extra))


def disagreements(args) -> int:
    version, run = prepare(), experiment.load_run(EVALS_DIR / "runs" / "dev" / "baseline.json")
    import json

    from app.evaluation import disagreement_study as study
    from app.guardrails.sentence_check import entailment
    from app.retrieval.embeddings import ModelRegistry

    lines = (EVALS_DIR / "ai_grades" / "disagreements.jsonl").read_text("utf-8").splitlines()
    rows = [row for row in map(json.loads, lines) if args.test or row["split"] == "dev"]
    embed = ModelRegistry.get_embeddings().embed_documents
    judged = study.judge_pairs(rows, embed, lambda pairs: [float(row[0]) for row in entailment.scores(pairs)])
    of_source, reader, asked = {document.source: document.id for document in load_corpus()}, load_questions("dev")[0], []
    for about in dict.fromkeys(row["about"] for row in rows if row["disagree"]):
        question = reader.model_copy(update={"question": study.QUESTIONS[about], "user_roles": ["public", "compliance"]})
        trace = experiment._retrieve_only(experiment._query_input(version, question))["trace"]
        passages = [{**chunk, "doc_id": of_source[chunk["source"]]} for chunk in trace["relevant_chunks"]]
        asked.append(study.asked_question(about, passages, rows, embed))
        for pair in asked[-1]["pairs"]:
            log(f"{about}:\n  - {pair[0][:300]}\n  - {pair[1][:300]}")
    text = study.disagreement_report(rows, judged, study.saved_questions(run, embed), asked)
    if not args.test:
        log(text)
        return 0
    return save("disagreement-check.md", text)


# --- the last step of the search (the rule is in last_step.py) ---


def last_step_cases(version: dict, questions: list) -> list:
    """What the real search hands to its last step, and how much evidence is left after every step before it."""
    from app.agent.graph import _build_initial_state
    from app.agent.nodes import analyze_and_expand_query
    from app.evaluation import last_step as study
    from app.retrieval.explain import SearchWatch
    from app.retrieval.hybrid import retrieval_engine
    from app.retrieval.postprocessor import context_postprocessor

    cases, handed, original = [], [], context_postprocessor.apply_negation_adjustment

    def step_before(query, passages):
        result = original(query, passages)
        handed.append([passage.model_copy() for passage in result])
        return result

    context_postprocessor.apply_negation_adjustment = step_before
    try:
        for number, question in enumerate(questions, start=1):
            state = _build_initial_state(experiment._query_input(version, question))
            state, watch = {**state, **analyze_and_expand_query(state)}, SearchWatch()
            handed.clear()
            found = retrieval_engine.retrieve(
                state["expanded_queries"], top_k=experiment.TOP_K, user_roles=question.user_roles, watch=watch,
                dense_weight=state["dense_weight"], sparse_weight=state["sparse_weight"],
            )
            quotes = {}
            for evidence in question.evidence:
                quotes.setdefault(evidence.part, []).append(evidence.quote)
            left = lambda some: len(frozenset().union(*(study.evidence_in(quotes, p.parent_content) for p in some))) / len(quotes)
            by_id, top = {passage.chunk_id: passage for passage in watch.pool}, experiment.TOP_K
            steps = (
                watch.fused, watch.merged, watch.pool,
                sorted(watch.pool, key=lambda passage: -passage.rerank_logit)[:top],
                [by_id[name] for name, _ in watch.reranked[:top]], handed[0][:top] if handed else [],
            )
            offered = handed[0] if handed else []
            case = study.Case(
                question.id, question.group, len(quotes), offered,
                [study.evidence_in(quotes, passage.parent_content) for passage in offered],
                dict(zip(study.STEPS, map(left, steps))),
            )
            if [p.chunk_id for p in study.WAYS[study.IN_THE_APP](offered, top)] != [p.chunk_id for p in found]:
                raise SystemExit(f"The copy of the last step differs from the real search for {question.id}.")
            cases.append(case)
            if number % 50 == 0:
                log(f"{number} of {len(questions)} questions")
    finally:
        context_postprocessor.apply_negation_adjustment = original
    return cases


def generated_questions(folder: Path, everyday: bool = False) -> list:
    """The questions that `scripts/finetune.py questions` wrote, or those that `rewrite` said in everyday words. They
    are not in the repository."""
    import json

    from app.evaluation.dataset import Question

    def accepted(name: str) -> list:
        return [row for row in map(json.loads, (folder / name).read_text("utf-8").splitlines()) if not row["rejected"]]

    rows = accepted("questions.jsonl")
    if everyday:
        known = {row["id"]: row for row in rows}
        rows = [{**known[row["id"]], "question": row["question"]} for row in accepted("rewritten.jsonl") if row["id"] in known]
    return [
        Question(
            id=f"{'eq' if everyday else 'gq'}-{number:03d}", type="single_fact" if len(row["quotes"]) == 1 else "multi_document",
            group=json.dumps(row["quotes"], sort_keys=True), question=row["question"], user_roles=["public", "compliance"],
            expected="answer", reference_answer="Not needed for the search.", drafted_by="a local model (generated)",
            evidence=[{"doc": doc, "quote": quote, "part": int(part)}
                      for (part, quotes), doc in zip(row["quotes"].items(), row["docs"]) for quote in quotes],
        )
        for number, row in enumerate(rows, start=1)
    ]  # fmt: skip


def answerable(split: str) -> list:
    return [question for question in load_questions(split) if question.expected == "answer" and question.evidence]


def copies(args) -> int:
    from app.evaluation import last_step as study
    from finetuning.telemetry import home_dir

    data = home_dir() / "data"
    questions = {
        "dev": answerable("dev"), "generated": generated_questions(data), "everyday": generated_questions(data, everyday=True)
    }  # fmt: skip
    version = prepare()
    cases = {name: last_step_cases(version, some) for name, some in questions.items()}
    test = last_step_cases(version, answerable("test")) if args.test else None
    without_the_reranker()
    fallback = {name: last_step_cases(version, questions[name]) for name in ("dev", "everyday")}
    return save("last-step.md", study.last_step_report(cases, experiment.TOP_K, test, fallback))


def without_the_reranker() -> None:
    """What the app does if the reranker cannot be loaded: it scores with shared words and the first search."""
    from app.retrieval.embeddings import ModelRegistry

    ModelRegistry._reranker, ModelRegistry._reranker_backend = None, "LexicalSemanticCrossScorerFallback"
    assert ModelRegistry.get_reranker() is None


# --- other models (the rule and the candidates are in model_choice.py) ---

ALONE_TOP = 10  # so many passages one search hands on for each version of the question
SAMPLE = 200  # passages for the speed of indexing
TOPS = f"One search alone is scored on its best {ALONE_TOP} passages, and the whole search on the {experiment.TOP_K} that it returns."


def fetch(args) -> int:
    from app.evaluation import model_choice, study_models

    os.environ["HF_HUB_OFFLINE"] = "0"
    for one in (*model_choice.EMBEDDING_MODELS, *model_choice.SPARSE_MODELS, model_choice.LATE_MODEL):
        study_models.folder(one["model"], download=True)
        log(f"{one['model']} is here, with the listed hash")
    return 0


class Bench:
    """The app with all passages, and the questions as it asks them."""

    def __init__(self, split: str = "dev", **environment: str):
        os.environ.update(environment)
        version = prepare()
        from app.agent.graph import _build_initial_state
        from app.agent.nodes import analyze_and_expand_query
        from app.retrieval.embeddings import ModelRegistry
        from app.retrieval.hybrid import retrieval_engine

        self.engine, self.models, self.questions = retrieval_engine, ModelRegistry, load_questions(split)
        self.groups = {question.id: question.group for question in self.questions}
        self.reranker = ModelRegistry.get_reranker()
        ModelRegistry._reranker = RememberingReranker(self.reranker)
        self.states = {}
        for question in self.questions:
            state = _build_initial_state(experiment._query_input(version, question))
            self.states[question.id] = {**state, **analyze_and_expand_query(state)}
        index = retrieval_engine._index
        self.texts = [retrieval_engine._chunks_by_id[cid].content for cid in index.order]
        self.sample = self.texts[:: len(self.texts) // SAMPLE][:SAMPLE]

    def ask(self, mode: str = "hybrid_graph_rerank", top_k: int = experiment.TOP_K, watches=None) -> dict:
        """Evidence recall and MRR of every question that the documents answer. The rights are checked for all."""
        from app.evaluation.scoring import score_retrieval
        from app.retrieval.explain import SearchWatch

        scores = {"evidence_recall": {}, "mrr": {}}
        for question in self.questions:
            state, watch = self.states[question.id], SearchWatch()
            found = self.engine.retrieve(
                state["expanded_queries"], mode=mode, top_k=top_k, user_roles=question.user_roles, watch=watch,
                dense_weight=state["dense_weight"], sparse_weight=state["sparse_weight"],
            )
            assert all(set(chunk.access_roles) & set(question.user_roles) for chunk in found), "a passage without rights"
            if question.expected == "answer" and question.evidence:
                one = score_retrieval(question, [chunk.parent_content for chunk in found], 1, top_k)
                for name in scores:
                    scores[name][question.id] = one[name]
                if watches is not None:
                    watches[question.id] = watch
        return scores

    def reading(self, readers: dict, size: int = 16) -> dict:
        """Passages per second. The models take turns, because other programs can slow down one of them."""
        from app.evaluation.model_choice import milliseconds

        parts = [self.sample[start : start + size] for start in range(0, len(self.sample) - size + 1, size)]
        return {name: f"{1000 * size / ms:.0f}" for name, ms in milliseconds(readers, parts, rounds=1).items()}

    def texts_of_questions(self) -> list:
        return [question.question for question in self.questions]


def _short(name: str) -> str:
    return name.split("/")[-1]


def _licence(name: str) -> str:
    from app import supply_chain

    return supply_chain.model(name)["licence"]


def sparse(args) -> int:
    bench = Bench()
    from app.evaluation import model_choice as mc
    from app.evaluation import study_models
    from app.retrieval import hybrid
    from app.retrieval.reranker import tokenize_content_words

    engine, usual, count = bench.engine, bench.engine._index, len(bench.texts)
    index = mc.InvertedIndex.of(mc.bm25_weights(usual.bm25), count)
    rows = [("BM25", "none needed", bench.ask("sparse", ALONE_TOP), bench.ask(), index, 0.0, {
        "Model on disk (MB)": "0", "Postings per passage": f"{index.postings / count:.0f}",
        "Passages indexed per second": "", "Passages cut": "0",
    })]  # fmt: skip

    def words_of(text):
        found = {}
        for word in tokenize_content_words(text):
            found[word] = found.get(word, 0.0) + 1.0
        return found

    readers, ways = {}, {
        "BM25": lambda text: index.scores(words_of(text)),
        "app": lambda text: usual.bm25.get_scores(tokenize_content_words(text)),
    }
    log(f"BM25 is measured: {count} passages")
    try:
        hybrid.tokenize_content_words = mc.remembering(tokenize_content_words)
        for candidate in mc.SPARSE_MODELS:
            name, model = _short(candidate["model"]), study_models.SparseModel(candidate)
            readers[name] = model.passages
            learned = mc.InvertedIndex.of(model.passages(bench.texts), count)
            engine._index = usual._replace(bm25=mc.LearnedWordSearch(learned, model.question))
            facts = {
                "Model on disk (MB)": f"{model.on_disk:.0f}", "Postings per passage": f"{learned.postings / count:.0f}",
                "Passages indexed per second": "",
                "Passages cut": str(mc.cut_passages(model.lengths(bench.texts), model.longest)),
            }  # fmt: skip
            rows.append(
                (name, _licence(candidate["model"]), bench.ask("sparse", ALONE_TOP), bench.ask(), learned, model.megabytes, facts)
            )
            ways[name] = lambda text, learned=learned, model=model: learned.scores(model.question(text))
            log(f"{name} is measured")
    finally:
        hybrid.tokenize_content_words, engine._index = tokenize_content_words, usual
    times, reading = mc.milliseconds(ways, bench.texts_of_questions()), bench.reading(readers)
    for name, *_, facts in rows:
        facts["Passages indexed per second"] = reading.get(name, "no model")
    table = [
        mc.Row(name, licence, mc.Cost(times[name], index.nbytes / 1e6 + megabytes), alone, whole, facts)
        for name, licence, alone, whole, index, megabytes, facts in rows
    ]
    text = mc.report(
        "BM25 against learned sparse models",
        [
            f"The {count:,} real passages. Only the word search is replaced, the rest of the search stays as in the app.",
            "**Learned sparse model:** it reads each passage and gives a weight to words of its vocabulary, also to words "
            "that are not in the passage. These two need no model for a question, only a table with one weight for each token.",
            TOPS,
            "The variant for passages without a model for questions was chosen because it can be as fast as BM25.",
        ],
        table, bench.groups, len(bench.questions),
        [
            "All rows use the same inverted index in numpy, so the times compare the methods and not two programs. The BM25 "
            f"of the app is written in plain Python and needs {times['app']:.1f} ms for the same scores.",
            "Memory is the index with 8 bytes for each posting, and the table of the learned models. Their large model is "
            "only needed when passages are added.",
        ],
        [
            "The spelling and the ids in these documents are clean. With other texts the learned words can help more or less.",
            "A real search engine packs the index better and skips most passages, so sizes and times differ there.",
        ],
    )  # fmt: skip
    return save("sparse-model-dev.md", text)


def late(args) -> int:
    bench = Bench(**PYTORCH)
    import numpy as np

    from app.config import settings
    from app.evaluation import model_choice as mc
    from app.evaluation import study_models
    from app.evaluation.scoring import score_retrieval

    model, name = study_models.LateModel(mc.LATE_MODEL), _short(mc.LATE_MODEL["model"])
    asked = model.question(study_models.CARD_QUESTION)
    own = [mc.maxsim(asked, passage) for passage in model.passages(study_models.CARD_PASSAGES)]
    if not np.allclose(own, study_models.CARD_SCORES, atol=0.02):
        raise SystemExit(f"The scores differ from the example on the model card: {own}")

    old, watches = bench.models._reranker, {}
    old_whole = bench.ask(watches=watches)
    pairs = list(old._known)  # every pair that the app reranks for these questions
    new = mc.LateReranker(model)
    new.prepare(text for _, text in pairs)
    raw = new.predict(pairs)
    new.turn = mc.same_range(raw, [float(old._known[pair]) for pair in pairs])
    log(f"{len(pairs)} pairs are scored")
    bench.models._reranker = new
    try:
        new_whole = bench.ask()
    finally:
        bench.models._reranker = old

    by_id = {question.id: question for question in bench.questions}

    def alone(reranker) -> dict:
        """The passages for the reranker in the order of its raw scores."""
        scores = {"evidence_recall": {}, "mrr": {}}
        for number, watch in watches.items():
            query = bench.states[number]["expanded_queries"][0].strip()
            points = [float(point) for point in reranker.predict([(query, chunk.content) for chunk in watch.pool])]
            best = sorted(range(len(points)), key=lambda place: -points[place])
            texts = [watch.pool[place].parent_content for place in best]
            one = score_retrieval(by_id[number], texts, 1, experiment.TOP_K)
            for key in scores:
                scores[key][number] = one[key]
        return scores

    pools = [
        [(bench.states[number]["expanded_queries"][0].strip(), chunk.content) for chunk in watch.pool]
        for number, watch in watches.items()
    ]
    times = mc.milliseconds(
        {
            "now": lambda pool: bench.reranker.predict(pool),
            "stored": lambda pool: new.predict(pool),
            "fresh": lambda pool: mc.LateReranker(model).predict(pool),
        },
        pools,
    )
    stored, count = model.stored_megabytes(bench.texts), len(bench.texts)
    weights = sum(one.numel() * one.element_size() for one in bench.reranker.model.parameters()) / 1e6
    tokenizer = bench.reranker.tokenizer
    long_pairs = mc.cut_passages(
        (len(ids) for ids in tokenizer([q for q, _ in pairs], [t for _, t in pairs], verbose=False)["input_ids"]), 512
    )
    usual = _short(settings.reranker_model)
    table = [
        mc.Row(usual, _licence(settings.reranker_model), mc.Cost(times["now"], weights), alone(old), old_whole, {
            "Model on disk (MB)": f"{study_models.folder(settings.reranker_model).joinpath('model.safetensors').stat().st_size / 1e6:.0f}",
            "Stored vectors (MB)": "0", "Passages indexed per second": "nothing to index", "Cut": f"{long_pairs} pairs",
        }),
        mc.Row(name, _licence(mc.LATE_MODEL["model"]), mc.Cost(times["stored"], model.megabytes + stored), alone(new), new_whole, {
            "Model on disk (MB)": f"{model.on_disk:.0f}", "Stored vectors (MB)": f"{stored:.0f}",
            "Passages indexed per second": bench.reading({"": model.passages})[""],
            "Cut": f"{mc.cut_passages(model.lengths(bench.texts), model.longest)} passages",
        }),
    ]  # fmt: skip
    text = mc.report(
        "The reranker against late interaction",
        [
            f"The {count:,} real passages. Only the reranker is replaced. Both get the same passages from the three searches.",
            "**Cross-encoder (the app today):** reads the question and one passage together, so it runs once for each pair.",
            f"**Late interaction (ColBERT):** one vector of {model.size} numbers for each token. For each token of the "
            "question it takes the most similar token of the passage and adds these similarities (MaxSim). The vectors of "
            "the passages can be made before any question comes.",
            "**One search alone** means here: the passages for the reranker, sorted only by its raw score. In the whole "
            "search the app adds shared words, and prefers passages that differ from each other.",
            "The app turns the score of its reranker into a probability. MaxSim has another range, so its scores were moved "
            "and stretched to the mean and the spread of the old ones. This used the scores of these questions, but no labels.",
            "The own code for ColBERT gives the scores of the example on the model card.",
        ],
        table, bench.groups, len(bench.questions),
        [
            f"The time is for the {max(len(pool) for pool in pools)} passages of one question. ColBERT has the vectors of the "
            f"passages ready. If it had to make them for each question, it would need {times['fresh']:.0f} ms.",
            f"The {stored:.0f} MB are the vectors of all passages with 16 bits per number. This is computed from the "
            "tokens. Only the passages that a question needs were really turned into vectors.",
        ],
        [
            "The app was built around its reranker: the limit for relevant passages fits its scores. ColBERT would need a new "
            "limit, and that was not measured here.",
            "ColBERT saves time and costs memory. Somebody with enough memory could set other limits. The limits here were not "
            "changed after the result was known.",
            "ColBERT can also search all passages by itself. Here it only sorts what the other searches found.",
            "Real ColBERT indexes pack the vectors into 1 or 2 bits per number. That needs less memory and was not tried.",
        ],
    )  # fmt: skip
    return save("late-interaction-dev.md", text)


def confirm_the_reranker() -> int:
    """Asks the test questions, which had no part in the decision, with PyTorch and with the winner."""
    bench = Bench("test", **PYTORCH)
    from app.config import settings
    from app.evaluation import reranker_ways as study
    from app.retrieval.onnx_reranker import SMALL, OnnxReranker

    old = bench.ask()["evidence_recall"]
    bench.models._reranker = OnnxReranker(settings.reranker_model, SMALL)
    new = bench.ask()["evidence_recall"]
    path = EVALS_DIR / "reports" / "reranker-ways.md"
    return save(path.name, study.with_confirmation(
        path.read_text(encoding="utf-8"), study.Way("PyTorch", 0, 0, old), study.Way("ONNX, 8 bits", 0, 0, new), bench.groups
    ))  # fmt: skip


def rerankers(args) -> int:
    """Six ways to rerank. The two services must run already, see the plan of specification 003."""
    if args.test:
        return confirm_the_reranker()
    bench = Bench(**PYTORCH)
    import threading

    import load_test
    from app.config import settings
    from app.evaluation import model_choice as mc
    from app.evaluation import reranker_ways as study
    from app.evaluation import study_models
    from app.retrieval.onnx_reranker import AT_ONCE, EXACT, SMALL, OnnxReranker

    old, watches = bench.models._reranker, {}
    today_scores = bench.ask(watches=watches)
    pairs, now = list(old._known), dict(old._known)
    pools = [
        [(bench.states[number]["expanded_queries"][0].strip(), chunk.content) for chunk in watch.pool] for number, watch in watches.items()
    ]
    best = lambda seen: {number: [name for name, _ in watch.reranked[: experiment.TOP_K]] for number, watch in seen.items()}
    log(f"{len(pools)} questions, {len(pairs)} pairs")

    def limited(places, model):
        def predict(pool):
            with places:
                return model.predict(pool)

        return predict

    onnx, onnx_memory, places = {}, {}, threading.Semaphore(AT_ONCE)
    for name, file in (("ONNX, 32 bits", EXACT), ("ONNX, 8 bits", SMALL)):
        before = load_test.private_megabytes()
        model = OnnxReranker(settings.reranker_model, file)
        onnx[name] = (model, limited(places, model))
        study.questions_per_second(onnx[name][1], pools, seconds=3)  # several questions need more memory than one
        onnx_memory[name] = load_test.private_megabytes() - before
    late_model = study_models.LateModel(mc.LATE_MODEL)
    late = mc.LateReranker(late_model)
    late.prepare(text for _, text in pairs)
    late.turn = mc.same_range(late.predict(pairs), [float(now[pair]) for pair in pairs])

    # PyTorch and its tokenizer take one question at a time, as in the app
    models = {"PyTorch (today)": (bench.reranker, limited(threading.Lock(), bench.reranker), 0, 93.0)}
    models.update({name: (*both, 0, onnx_memory[name]) for name, both in onnx.items()})
    for name, address, parts, container in (("TEI, processor", args.cpu, 1, "rag-tei-cpu"), ("TEI, graphics card", args.gpu, 2, "rag-tei-gpu")):
        if address:
            service = study_models.ServiceReranker(address)
            models[name] = (service, service.predict, parts, _memory_of(container))
    left_out = [] if args.cpu else [
        "**TEI on the processor was only in the first run.** It answered 1.8 questions per second with the scores of PyTorch. Docker "
        "and the study together need too much memory for this laptop."
    ]  # fmt: skip
    models["ColBERT"] = (late, limited(threading.Lock(), late), 0, late_model.megabytes + late_model.stored_megabytes(bench.texts))
    models["No reranker"] = (None, None, 0, 0.0)

    timed = {name: call for name, (_, call, _, _) in models.items() if call}
    alone = mc.milliseconds(timed, pools[:: 2 if args.pause else 1], rounds=1)
    log(f"alone: {alone}")
    speeds = {name: [] for name in timed}
    for turn in range(3):  # the ways take turns, so that a hot computer affects all of them
        for name in list(timed)[:: -1 if turn % 2 else 1]:
            time.sleep(args.pause)
            speeds[name].append(study.questions_per_second(timed[name], pools, seconds=args.seconds))
            log(f"round {turn + 1}, {name}: {speeds[name][-1]:.1f} per second")
    log(f"questions per second: { {name: [round(one, 1) for one in seen] for name, seen in speeds.items()} }")

    rows = []
    for name, (model, _, parts, megabytes) in models.items():
        if name == "PyTorch (today)":
            scores, seen, largest = today_scores, watches, None
        else:
            seen, bench.models._reranker = {}, model
            try:
                scores = bench.ask(watches=seen)
            finally:
                bench.models._reranker = old
            same_scale = model is not None and model is not late
            largest = max(abs(one - float(now[pair])) for one, pair in zip(model.predict(pairs), pairs)) if same_scale else None
        same = sum(set(best(seen)[number]) == set(names) for number, names in best(watches).items()) / len(watches)
        rows.append(study.Way(
            name, median(speeds[name]) if name in speeds else float("inf"), parts, scores["evidence_recall"], alone.get(name, 0.0),
            megabytes, same, largest, needs_answers=model is None,
        ))  # fmt: skip
        log(f"{name}: {rows[-1].speed:.1f} per second, recall {sum(rows[-1].recall.values()) / len(rows[-1].recall):.3f}, same {same:.0%}")
    import pickle

    if args.keep:
        args.keep.write_bytes(pickle.dumps((rows, bench.groups)))
    return save("reranker-ways.md", study.report(rows, bench.groups, [
        f"The {len(pools)} `dev` questions that the documents answer, each with the {max(map(len, pools))} passages that the search hands to the reranker.",
        "Speed: the reranking alone, without the rest of the search. Eight callers send the next question as soon as they have an "
        f"answer. The median of three rounds of {args.seconds:g} seconds.",
        "One laptop with 4 cores (8 threads) and a small graphics card (RTX 3050 with 4 GB).",
        "PyTorch and ColBERT take one question at a time, because their tokenizer does not allow more. The app does the same.",
        f"ONNX takes {AT_ONCE} questions at a time, and one passage after the other. The app does the same.",
        "The memory of a service is that of its whole container. PyTorch itself is not counted, because the search model needs it too. "
        "That of ONNX was read after eight callers had used it for 3 seconds.",
        "**This is the second run, and the first one chose the same way.** It gave ONNX all 15 passages of a question at once. With 8 "
        "bits it answered 6.2 questions per second, and four questions at a time let its memory grow to 1,116 MB. The first report "
        "said 170 MB, because it had only looked at one question at a time.",
        "ColBERT has the vectors of all passages ready. Its scores were moved to the range of the old ones.",
        *left_out,
        *([] if args.gpu else [
            "**TEI on the graphics card is missing.** The computer crashed during the first run of this comparison. The likely "
            "trigger was a mistake in the study, which used up the memory. It is repaired, but the card was left out to be "
            "careful. The language model needs it anyway.",
        ]),
    ]))  # fmt: skip


def _memory_of(container: str) -> float:
    import subprocess

    said = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container], capture_output=True, text=True)
    amount = said.stdout.split("/")[0].strip()
    return float(amount[:-3]) * (1024 if amount.endswith("GiB") else 1)


def embedders(args) -> int:
    bench = Bench()
    import numpy as np

    from app import supply_chain
    from app.evaluation import model_choice as mc
    from app.evaluation import study_models, vector_size

    engine, usual, app_model, rows, ways = bench.engine, bench.engine._index, bench.engine._embedder, [], {}
    readers = {}
    everyone = np.arange(len(bench.texts))
    try:
        for candidate in mc.EMBEDDING_MODELS:
            name, model = _short(candidate["model"]), study_models.Embedder(candidate)
            readers[name] = model.embed_documents
            if rows:
                version = f"{candidate['model']}@{supply_chain.model(candidate['model'])['revision']}|{candidate['passage']}"
                kept = experiment.CachedEmbeddings(model, version, EVALS_DIR / ".cache" / "embeddings.sqlite")
                vectors = vector_size.of_length_one(np.array(kept.embed_documents(bench.texts), dtype=np.float32))
                engine._index, engine._embedder = usual._replace(vectors=vectors), model  # always both, never one
            else:  # the app itself, and a check that the study loads the same model
                vectors = usual.vectors
                same = vector_size.of_length_one(np.array(model.embed_documents(bench.sample[:8]), dtype=np.float32))
                known = vectors[:: len(bench.texts) // SAMPLE][:8]
                assert np.sum(same * known, axis=1).min() > 0.999, "the study loads another model than the app"
            facts = {
                "Dimensions": str(vectors.shape[1]), "Model on disk (MB)": f"{model.on_disk:.0f}",
                "Passages indexed per second": "", "Longest input (tokens)": str(model.longest),
                "Passages cut": str(mc.cut_passages(model.lengths(bench.texts), model.longest)),
            }  # fmt: skip
            megabytes = model.megabytes + vectors.nbytes / 1e6
            rows.append((name, _licence(candidate["model"]), megabytes, bench.ask("dense", ALONE_TOP), bench.ask(), facts))
            exact = vector_size.exact(vectors)
            ways[name] = lambda text, model=model, exact=exact, vectors=vectors: vector_size.search(
                exact, vectors, np.asarray(model.embed_query(text), dtype=np.float32), everyone, ALONE_TOP, 1
            )
            log(f"{name} is measured")
    finally:
        engine._index, engine._embedder = usual, app_model
    times, reading = mc.milliseconds(ways, bench.texts_of_questions()), bench.reading(readers)
    for name, *_, facts in rows:
        facts["Passages indexed per second"] = reading[name]
    table = [
        mc.Row(name, licence, mc.Cost(times[name], megabytes), alone, whole, facts)
        for name, licence, megabytes, alone, whole, facts in rows
    ]
    text = mc.report(
        "Small embedding models",
        [
            f"The {len(bench.texts):,} real passages. Only the vectors of the dense search and of the question are replaced.",
            TOPS,
            "Each model gets the words before a question or a passage that its model card asks for.",
        ],
        table, bench.groups, len(bench.questions),
        [
            "The time is for the vector of one question and an exact search in all passages. Memory is the weights with 32 "
            "bits per number and the vectors of all passages. A file on the disk can be smaller, with 16 bits per number.",
            "A longer text than the longest input is cut, and the end is not in the vector.",
        ],
        [
            "The other settings of the app were chosen with the current model. That can favour it.",
            "Models with the same number of dimensions fit into the same database, but their vectors cannot be mixed. Nothing "
            "would report such a mistake. A change needs new vectors for all passages, see `model-move.md`.",
        ],
    )  # fmt: skip
    return save("embedding-models-dev.md", text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for function, help_text in (
        (vectors, "compare smaller vectors with the exact ones"),
        (weights, "learn the weights of the three searches with cross-validation"),
        (bonuses, "compare the bonus for new documents and for high version numbers with none"),
        (stability, "ask the same questions with typos, in capitals and in other forms"),
        (disagreements, "check the hints about documents that state different values"),
        (copies, "show where evidence is lost, and compare the last step with others"),
        (fetch, "download the other models"),
        (sparse, "compare BM25 with learned sparse models"),
        (late, "compare the reranker with late interaction"),
        (embedders, "compare small embedding models"),
        (rerankers, "compare six ways to run the reranker"),
    ):
        commands.add_parser(function.__name__, help=help_text).set_defaults(function=function)
    commands.choices["disagreements"].add_argument(
        "--test", action="store_true", help="also use the test pairs, once, and write the report"
    )
    ways = commands.choices["rerankers"]
    ways.add_argument("--test", action="store_true", help="only ask the test questions, once, and add them to the report")
    ways.add_argument("--cpu", help="address of TEI on the processor, in the container rag-tei-cpu")
    ways.add_argument("--gpu", help="address of TEI on the graphics card, in the container rag-tei-gpu")
    ways.add_argument("--seconds", type=float, default=6.0, help="how long each way is measured in each of three rounds")
    ways.add_argument("--pause", type=float, default=0.0, help="seconds of rest before each measurement, so that a laptop cools down")
    ways.add_argument("--keep", type=Path, help="also save the raw numbers here")
    commands.choices["copies"].add_argument("--test", action="store_true", help="also ask the test questions, once")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != REPEATABLE["PYTHONHASHSEED"]:
        return subprocess.run([sys.executable, __file__, *sys.argv[1:]], env={**os.environ, **REPEATABLE}).returncode
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
