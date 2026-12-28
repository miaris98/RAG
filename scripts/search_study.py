"""Measures possible changes of the search on the real passages and the dev questions, and writes a Markdown report.

  python scripts/search_study.py vectors    smaller vectors: memory against passages found (some minutes)
  python scripts/search_study.py weights    learned weights of the three searches (some minutes)
  python scripts/search_study.py stability  typos, capitals and other forms of the same question (about half an hour)

All need the real embedding model and reranker. No language model runs, and nothing in the app
changes: what is replaced, is replaced in this process only.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for function, help_text in (
        (vectors, "compare smaller vectors with the exact ones"),
        (weights, "learn the weights of the three searches with cross-validation"),
        (stability, "ask the same questions with typos, in capitals and in other forms"),
        (disagreements, "check the hints about documents that state different values"),
    ):
        commands.add_parser(function.__name__, help=help_text).set_defaults(function=function)
    commands.choices["disagreements"].add_argument(
        "--test", action="store_true", help="also use the test pairs, once, and write the report"
    )
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != REPEATABLE["PYTHONHASHSEED"]:
        return subprocess.run([sys.executable, __file__, *sys.argv[1:]], env={**os.environ, **REPEATABLE}).returncode
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
