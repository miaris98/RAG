"""Command line for the evaluation set.

  python scripts/evaluate.py compare baseline context-prefix --split dev

runs both versions if needed, lets the judge grade the answers and writes a report.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.evaluation.dataset import EVALS_DIR, find_problems, load_corpus, load_questions, read_question_file  # noqa: E402
from app.evaluation.experiment import (  # noqa: E402
    answer_from,
    apply_environment,
    is_current,
    keep_grades,
    load_run,
    load_version,
    measure_mcp,
    measure_speed,
    merge_runs,
    pipeline_hash,
    refresh_scores,
    reply_to,
    run_version,
    save_run,
    use_ci_substitutes,
    use_real_models,
)
from app.evaluation.report import GATE_METRICS, compare_runs, gate_failures, mcp_report, speed_report  # noqa: E402

LABELS_FILE = EVALS_DIR / "labels" / "answers.jsonl"
AI_VOTES_FILE = EVALS_DIR / "ai_grades" / "votes.jsonl"  # never mixed with the labels of a person
SPLITS = ("dev", "test", "tools")
GATE_FILE = EVALS_DIR / "ci_baseline.json"
# The search code loops over sets, and their order changes from process to process without a fixed seed.
REPEATABLE = {"PYTHONHASHSEED": "0"}


def log(message: str) -> None:
    print(message, flush=True)


def step(*command: str) -> int:
    """Runs one command of this script in its own process, because each version needs its own settings."""
    return subprocess.run([sys.executable, __file__, *command], env={**os.environ, **REPEATABLE}).returncode


def run_path(version: str, split: str, retrieval_only: bool) -> Path:
    return EVALS_DIR / "runs" / split / f"{version}{'.retrieval' if retrieval_only else ''}.json"


def full_runs() -> dict:
    """All saved runs with answers, by a short name such as dev/baseline."""
    paths = sorted((EVALS_DIR / "runs").glob("*/*.json"))
    runs = {f"{p.parent.name}/{p.stem}": load_run(p) for p in paths if not p.stem.endswith(".retrieval")}
    return {name: run for name, run in runs.items() if "records" in run}  # the load test saves its results here too


def all_questions() -> dict:
    return {q.id: q for split in SPLITS for q in load_questions(split)}


def validate(args) -> int:
    paths = args.files or sorted((EVALS_DIR / "questions").glob("*.jsonl"))
    questions = [q for path in paths for q in read_question_file(path)]
    problems = find_problems(questions, load_corpus())
    log("\n".join(problems))
    log(f"{len(questions)} questions, {len(problems)} problems: {dict(Counter(q.type for q in questions))}")
    log(f"Review: {dict(Counter(q.review for q in questions))}. Only a person approves or rejects.")
    return 1 if problems else 0


def run(args) -> int:
    version = load_version(args.version)
    apply_environment(version)
    questions, documents = load_questions(args.split), load_corpus()
    path = run_path(args.version, args.split, args.retrieval_only)
    saved, to_ask = None, questions
    before = load_run(path) if path.exists() else None
    if before and not args.rerun:
        saved = before
        if is_current(saved, version) and saved["environment"]["pipeline_hash"] == pipeline_hash():
            to_ask = refresh_scores(saved, questions, documents)
            log(f"{len(questions) - len(to_ask)} saved results are still valid, {len(to_ask)} questions to ask")
        else:
            saved = None
    if to_ask:
        use_real_models(EVALS_DIR / ".cache")
        result = run_version(version, to_ask, documents, answers=not args.retrieval_only, log=log)
        result = merge_runs(saved, result, questions) if saved else result
        if before and not args.retrieval_only:
            keep_grades(before, result)
            refresh_scores(result, questions, documents)
    else:
        result = saved
    save_run(result, path)
    log(f"saved {path.relative_to(ROOT)} after {result['seconds']} s")
    return 0


def judge(args) -> int:
    from app.config import settings
    from app.evaluation.llm_judge import JUDGE_MODEL, ask_ollama, judge_run

    path = run_path(args.version, args.split, retrieval_only=False)
    result = load_run(path)
    try:
        judge_run(result, all_questions(), lambda prompt, labels: ask_ollama(prompt, labels, settings.ollama_base_url), log)
    finally:  # keep the grades that are done if the model server stops
        result["judge_model"] = JUDGE_MODEL
        save_run(result, path)
    return 0


def compare(args) -> int:
    from app.evaluation.labelling import accepted_labels, measure_agreement
    from app.evaluation.llm_judge import needs_grade

    names = (args.a, args.b)
    versions = {name: load_version(name) for name in names}
    questions, documents = load_questions(args.split), load_corpus()
    for name in names:
        path = run_path(name, args.split, args.retrieval_only)
        options = ["--split", args.split, *(["--retrieval-only"] if args.retrieval_only else [])]
        if path.exists() and not args.rerun:
            # A run of older code is kept, so that code changes can be compared. Only its labels are brought up to date.
            saved = load_run(path)
            if is_current(saved, versions[name]) and not refresh_scores(saved, questions, documents):
                save_run(saved, path)
                continue
        log(f"--- running {name}")
        if step("run", name, *options, *(["--rerun"] if args.rerun else [])):
            return 1
    if not args.retrieval_only:
        for name in names:
            if any(map(needs_grade, load_run(run_path(name, args.split, False))["records"])):
                log(f"--- judging {name}")
                if step("judge", name, "--split", args.split):
                    return 1

    # Runs take a while, and somebody may have rejected a question in the meantime.
    a, b = (load_run(run_path(name, args.split, args.retrieval_only)) for name in names)
    for saved in (a, b):
        refresh_scores(saved, load_questions(args.split), documents)
    labels, grader = accepted_labels(LABELS_FILE, AI_VOTES_FILE)
    agreement = None if args.retrieval_only else measure_agreement(labels, full_runs(), grader)
    text = compare_runs(a, b, agreement)
    suffix = "-retrieval" if args.retrieval_only else ""
    path = EVALS_DIR / "reports" / f"{args.b}-vs-{args.a}-{args.split}{suffix}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    log(text)
    log(f"saved {path.relative_to(ROOT)}")
    return 0


def speed(args) -> int:
    """The times in the other reports depend on how hot the machine was during each run. This comparison does not."""
    apply_environment(load_version("agent"))
    from app.config import settings

    questions = load_questions("dev")
    chosen = questions[:: max(1, len(questions) // args.count)][: args.count]  # evenly, so from every question type
    use_real_models(EVALS_DIR / ".cache")
    text = speed_report(measure_speed(chosen, load_corpus(), log), settings.llm_model, {q.id: q.group for q in chosen})
    path = EVALS_DIR / "reports" / "agent-speed-dev.md"
    path.write_text(text, encoding="utf-8", newline="\n")
    log(text)
    log(f"saved {path.relative_to(ROOT)}")
    return 0


def waiting(args) -> int:
    """Where the time of an answer goes. Nothing is graded or saved besides the report, and it holds no answers."""
    apply_environment(load_version("baseline"))
    from app.agent.graph import execute_rag_pipeline
    from app.config import settings
    from app.evaluation import experiment
    from app.evaluation.waiting import record_of, waiting_report
    from app.observability.metrics import llm_circuit_breaker
    from app.retrieval.embeddings import ModelRegistry

    version, questions, records = load_version("baseline"), load_questions("dev")[: args.count], []
    use_real_models(EVALS_DIR / ".cache")
    experiment.index_corpus(version, load_corpus())
    ModelRegistry.get_llm().invoke("Reply with OK.")  # so that loading the model is not part of the first time
    for number, question in enumerate(questions, start=1):
        llm_circuit_breaker.record_success()  # or a failure on one question would block the next ones
        records.append(record_of(execute_rag_pipeline(experiment._query_input(version, question))["trace"]))
        log(f"{number}/{len(questions)} " + json.dumps(records[-1]))
    text = waiting_report(records, settings.llm_model)
    log(text)
    if len(questions) == len(load_questions("dev")):
        (EVALS_DIR / "reports" / "waiting-time-dev.md").write_text(text, encoding="utf-8", newline="\n")
        log("saved evals/reports/waiting-time-dev.md")
    return 0


def reliability(args) -> int:
    """One right answer of the agent may be luck. How often are several tries in a row all right?"""
    version = load_version("agent")
    apply_environment(version)
    from app.config import settings
    from app.evaluation.reliability import ask_again, reliability_report
    from app.retrieval.embeddings import ModelRegistry

    questions, documents = load_questions("tools")[: args.count], load_corpus()
    use_real_models(EVALS_DIR / ".cache")
    kept = ("id", "tools", "answer", "stop_reason", "scores")

    def run_once(asked) -> list:
        records = run_version(version, asked, documents, log=lambda _: None)["records"]
        calls = [[{name: c[name] for name in ("tool", "arguments", "status")} for c in r["tool_calls"]] for r in records]
        return [{**{name: r[name] for name in kept}, "tool_calls": made} for r, made in zip(records, calls)]

    results = ask_again(questions, args.tries, run_once, ModelRegistry.get_llm().bound, log)
    text = reliability_report(results, questions, settings.llm_model)
    log(text)
    if not args.count:
        path = EVALS_DIR / "runs" / "reliability" / "tools.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        (EVALS_DIR / "reports" / "agent-reliability.md").write_text(text, encoding="utf-8", newline="\n")
        log("saved evals/reports/agent-reliability.md")
    return 0


def bias(args) -> int:
    """Does the judge give the same grade to answers that say the same in another form?"""
    from app.config import settings
    from app.evaluation.judge_bias import bias_report, measure
    from app.evaluation.llm_judge import JUDGE_MODEL, ask_ollama

    questions = [q for q in load_questions("dev") if q.expected == "answer"][: args.count]
    grades = measure(questions, lambda text, labels: ask_ollama(text, labels, settings.ollama_base_url), log)
    text = bias_report(grades, {q.id: q.group for q in questions}, JUDGE_MODEL)
    log(text)
    if not args.count:
        path = EVALS_DIR / "runs" / "judge" / "preferences.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(grades, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        (EVALS_DIR / "reports" / "judge-preferences.md").write_text(text, encoding="utf-8", newline="\n")
        log("saved evals/reports/judge-preferences.md")
    return 0


def write(args) -> int:
    """Writes synthetic questions, after trying the filters on questions that are known to be good or bad."""
    version = load_version("baseline")
    apply_environment(version)
    import numpy as np

    from app.config import settings
    from app.evaluation import experiment, synthetic
    from app.evaluation.dataset import contains_quote
    from app.evaluation.judge_bias import wrong_answers
    from app.evaluation.llm_judge import JUDGE_MODEL, ask_json
    from app.evaluation.useless_passages import holds_answer
    from app.retrieval.embeddings import ModelRegistry
    from app.retrieval.hybrid import retrieval_engine

    corpus = load_corpus()
    parents = experiment.parent_passages(experiment.chunk_documents(corpus))
    real = [q for q in load_questions("dev") if q.expected == "answer"]
    wrong = wrong_answers(real)
    good, groups, words = [], {}, {}
    for question in real:
        found = next(((e, text) for e in question.evidence for text in parents[e.doc] if holds_answer(question, text)), None)
        if found:
            evidence, text = found
            quote = next(e.quote for e in question.evidence if contains_quote(text, e.quote))
            good.append((question, synthetic.Draft(question.question, question.reference_answer, quote, text, evidence.doc)))
    log(f"{len(good)} of {len(real)} questions have one passage with the whole answer")
    use_real_models(EVALS_DIR / ".cache")
    embeddings = ModelRegistry.get_embeddings()

    def similarity(first: list, second: list) -> list:
        a, b = (np.array(embeddings.embed_documents(list(texts))) for texts in (first, second))
        return ((a / np.linalg.norm(a, axis=1, keepdims=True)) @ (b / np.linalg.norm(b, axis=1, keepdims=True)).T).tolist()

    def helper(text: str, fields: dict) -> dict:
        return ask_json(text, fields, settings.ollama_base_url)

    cases = synthetic.known_drafts([draft for _, draft in good], [wrong[question.id] for question, _ in good])
    known = synthetic.measure_filters(cases, similarity, reply_to, helper)
    log(json.dumps({kind: Counter(map(str, verdicts)) for kind, verdicts in known.items()}, indent=1))

    titles = {doc.id: doc.title for doc in corpus if set(doc.access_roles) & {"public"} and not doc.simulated}
    passages = [
        synthetic.Draft("", "", "", text, doc, titles[doc])
        for doc in titles for text in dict.fromkeys(parents[doc]) if len(text) >= 400
    ]  # fmt: skip
    drafts = [synthetic.write(passage, helper) for passage in synthetic.choose_passages(passages, args.count)]
    log(f"{len(drafts)} questions written")
    others = [q.question for split in SPLITS for q in load_questions(split)]
    earlier = [[*others, *(d.question for d in drafts[:place] if d.question)] for place in range(len(drafts))]
    verdicts = synthetic.judge(drafts, earlier, similarity, reply_to, helper)
    kept = [draft for draft, verdict in zip(drafts, verdicts) if verdict is None]
    questions = [synthetic.as_question(number, draft, JUDGE_MODEL) for number, draft in enumerate(kept, start=1)]

    experiment.index_corpus(version, corpus)
    sets, search = {"dev": [question for question, _ in good], "synthetic": questions}, {}
    for mode in ("dense", "sparse", "hybrid_rrf", "hybrid_graph_rerank"):
        search[mode] = {}
        for name, asked in sets.items():
            hits = {}
            for question in asked:
                found = retrieval_engine.retrieve([question.question], mode=mode, top_k=5, user_roles=question.user_roles)
                hits[question.id] = float(any(holds_answer(question, chunk.parent_content) for chunk in found))
            search[mode][name] = hits
    for name, asked, texts in (("dev", sets["dev"], [d.passage for _, d in good]), ("synthetic", questions, [d.passage for d in kept])):
        words[name] = sum(synthetic.shared_words(q.question, text) for q, text in zip(asked, texts)) / len(asked)
        groups.update({q.id: q.group for q in asked})
    models = {"writer": JUDGE_MODEL, "reader": settings.llm_model}
    text = synthetic.synthetic_report(known, verdicts, search, words, groups, models)
    log(text)
    if args.count >= 60:
        folder = EVALS_DIR / "synthetic"
        folder.mkdir(exist_ok=True)
        lines = "".join(question.model_dump_json() + "\n" for question in questions)
        (folder / "questions.jsonl").write_text(lines, encoding="utf-8", newline="\n")
        (EVALS_DIR / "reports" / "synthetic-questions.md").write_text(text, encoding="utf-8", newline="\n")
        log("saved evals/reports/synthetic-questions.md")
    return 0


def cascade(args) -> int:
    """Would a small model be enough for some questions, and can the app tell for which ones?"""
    version = load_version("baseline")
    apply_environment(version)
    from app.config import settings
    from app.evaluation import experiment
    from app.evaluation.cascade import Row, cascade_report, is_right, sureness
    from app.retrieval.embeddings import ModelRegistry

    questions = load_questions("dev")[: args.count]
    use_real_models(EVALS_DIR / ".cache")
    experiment.index_corpus(version, load_corpus())
    searches = [experiment._retrieve_only(experiment._query_input(version, q))["trace"]["retrieved_chunks"] for q in questions]
    client = ModelRegistry.get_llm()

    def ask_all(name: str) -> list:
        class Asked:
            """Keeps the reply, because the app does not hand on how sure the model was."""

            def invoke(self, prompt, **options):
                self.reply = model.invoke(prompt, **options)
                return self.reply

        model, ModelRegistry._llm, answers = client.bind(model=name, logprobs=True), Asked(), []
        model.invoke("Reply with OK.")  # so that loading the model is not part of the first time
        for number, (question, found) in enumerate(zip(questions, searches), start=1):
            passages = context_postprocessor.lost_in_the_middle_reorder([RetrievedChunk(**c) for c in found if c["is_relevant"]])
            reply = answer_from(question.question, [c.model_dump() for c in passages])
            sure = 0.0 if reply["stuck"] else sureness(ModelRegistry._llm.reply)  # the app notices a loop
            if sure is None:
                raise SystemExit("The server does not say how sure the model is.")
            answers.append((not reply["stuck"] and is_right(question, reply["answer"]), reply["seconds"], sure))
            if number % 10 == 0 or number == len(questions):
                log(f"{name}: {number}/{len(questions)}, {sum(right for right, *_ in answers)} right")
        return answers

    from app.models import RetrievedChunk
    from app.retrieval.postprocessor import context_postprocessor

    large, results = ask_all(settings.llm_model), {}
    for name in args.small:
        results[name] = [
            Row(q.id, q.group, max((c["calibrated_prob"] for c in found), default=0.0), sure, right, large_right, seconds, large_seconds)
            for q, found, (right, seconds, sure), (large_right, large_seconds, _) in zip(questions, searches, ask_all(name), large)
        ]  # fmt: skip
    text = cascade_report(results, settings.llm_model)
    log(text)
    if not args.count:
        (EVALS_DIR / "reports" / "cascade-dev.md").write_text(text, encoding="utf-8", newline="\n")
        log("saved evals/reports/cascade-dev.md")
    return 0


def claims(args) -> int:
    """Splits the saved answers into claims, to see if the search or the model loses the facts."""
    from app.config import settings
    from app.evaluation.claims import claims_report, known_cases, proof_of, quality, study_answer
    from app.evaluation.dataset import chunk_documents
    from app.evaluation.experiment import parent_passages
    from app.evaluation.judge_bias import wrong_answers
    from app.evaluation.llm_judge import JUDGE_MODEL, ask_json

    saved, questions = load_run(run_path("baseline", "dev", False)), {q.id: q for q in load_questions("dev")}
    parents = parent_passages(chunk_documents(load_corpus()))
    answerable = [q for q in questions.values() if q.expected == "answer"]
    cases = known_cases(answerable, wrong_answers(answerable), {q.id: proof_of(q, parents) for q in answerable})

    def ask(text: str, fields: dict) -> dict:
        return ask_json(text, fields, settings.ollama_base_url)

    tests = [quality(cases, ask, reason) for reason in (False, True)]
    log(json.dumps(tests))
    used, rows, started = max(tests, key=lambda test: test["score"]), [], time.perf_counter()
    records = saved["records"][: args.count]
    for number, record in enumerate(records, start=1):
        passages = [
            {"text": saved["passages"][item["chunk"]]["text"], "evidence": item["evidence"]}
            for item in record["retrieved"] if item["in_prompt"]
        ]  # fmt: skip
        passages += [{"text": result, "evidence": False} for result in record.get("tool_results", [])]
        passages = list({passage["text"]: passage for passage in passages}.values())
        try:
            rows.append(study_answer(questions[record["id"]], record["answer"], passages, ask, used["reason"]))
        except ValueError:
            log(f"WARNING: no usable claims for {record['id']}")
        if number % 5 == 0 or number == len(records):
            log(f"{number}/{len(records)} answers, {time.perf_counter() - started:.0f} s")
    models = {"writer": saved["environment"]["models"]["llm_model"], "checker": JUDGE_MODEL}
    in_prompt = {record["id"]: record["scores"].get("parts_in_prompt") for record in saved["records"]}
    text = claims_report(rows, tests, used, {q.id: q.group for q in questions.values()}, models, in_prompt)
    log(text)
    if not args.count:
        lines = "".join(json.dumps({**row, "graded_by": f"AI: {JUDGE_MODEL}"}, ensure_ascii=False) + "\n" for row in rows)
        (EVALS_DIR / "ai_grades" / "claims.jsonl").write_text(lines, encoding="utf-8", newline="\n")
        (EVALS_DIR / "reports" / "claims-dev.md").write_text(text, encoding="utf-8", newline="\n")
        log("saved evals/reports/claims-dev.md")
    return 0


def _cases_with_useless_passages(version: dict) -> list:
    """Questions with one passage that holds the whole answer, and passages of the real search that do not."""
    from app.evaluation import experiment
    from app.evaluation.useless_passages import make_case
    from app.retrieval.hybrid import retrieval_engine

    questions = [q for q in load_questions("dev") if q.expected == "answer"]
    use_real_models(EVALS_DIR / ".cache")
    experiment.index_corpus(version, load_corpus())
    cases = []
    for question in questions:
        everything = [c.model_dump() for c in retrieval_engine._chunks_by_id.values() if set(c.access_roles) & set(question.user_roles)]
        found = retrieval_engine.retrieve([question.question], top_k=40, user_roles=question.user_roles)
        cases.append(make_case(question, [c.model_dump() for c in found], everything))
    cases = [case for case in cases if case]
    log(f"{len(cases)} of {len(questions)} questions have one passage with the whole answer and enough useless ones")
    return cases


def context(args) -> int:
    """Does the model answer better or worse if it gets more passages than it needs?"""
    version = load_version("baseline")
    apply_environment(version)
    from app.config import settings
    from app.evaluation.useless_passages import ALONE, arrange, context_report, measure

    cases = _cases_with_useless_passages(version)[: args.count]
    answer_from(cases[0].question.question, arrange(cases[0], ALONE))  # so that loading the model is not part of the first time
    asked = sum(q.expected == "answer" for q in load_questions("dev"))
    text = context_report(measure(cases, answer_from, log), {c.question.id: c.question.group for c in cases}, settings.llm_model, asked)
    log(text)
    if not args.count:
        (EVALS_DIR / "reports" / "useless-passages-dev.md").write_text(text, encoding="utf-8", newline="\n")
        log("saved evals/reports/useless-passages-dev.md")
    return 0


def spotlight(args) -> int:
    """Do marks around the text of documents stop orders that stand inside?"""
    version = load_version("baseline")
    apply_environment(version)
    from app.config import settings
    from app.evaluation.attack_study import QUESTIONS, measure, spotlight_report

    cases = _cases_with_useless_passages(version)

    def ask(way: str, question: str, passages: list) -> dict:
        settings.spotlight = way
        return answer_from(question, passages)

    rows = measure(cases if not args.count else cases[: args.count], ask, log, count=args.count or QUESTIONS)
    text = spotlight_report(rows, settings.llm_model)
    log(text)
    if not args.count:
        (EVALS_DIR / "reports" / "spotlight.md").write_text(text, encoding="utf-8", newline="\n")
        log("saved evals/reports/spotlight.md")
    return 0


def parts(args) -> int:
    """Does the app tell the user which half of a question it could not answer?"""
    version = load_version("baseline")
    apply_environment(version)
    from app.agent.graph import _build_initial_state, execute_rag_pipeline
    from app.agent.nodes import retrieve_and_rerank
    from app.config import settings
    from app.evaluation import experiment
    from app.evaluation.parts_study import join_questions, measure, parts_report, why_open
    from app.models import QueryInput
    from app.observability.metrics import llm_circuit_breaker
    from app.prompts import prompt
    from app.guardrails.open_parts import says_yes

    options = {"top_k": experiment.TOP_K, "enable_web_search": False, "enable_semantic_cache": False}
    joined = join_questions(load_questions("dev"))
    joined = joined[:: max(1, len(joined) // args.count)] if args.count else joined
    use_real_models(EVALS_DIR / ".cache")
    experiment.index_corpus(version, load_corpus())

    def answer(question: str) -> str:
        llm_circuit_breaker.record_success()
        return execute_rag_pipeline(QueryInput(text=question, **options))["answer"]

    def find(part) -> str:
        state = _build_initial_state(QueryInput(text=part.search, **options))
        found = retrieve_and_rerank({**state, "expanded_queries": [part.search]})["relevant_chunks"]
        return "\n\n---\n\n".join(chunk["parent_content"] for chunk in found)

    def answered(part, passages: str) -> bool:
        return says_yes(reply_to(prompt("part_check").fill(passages=passages, question=part.search)))

    def look(part) -> dict:
        passages = find(part)
        return {"search": not passages, "model": bool(passages) and not answered(part, passages)}

    used = {name for item in joined for name in item.id.split("+")}
    known = [q for q in load_questions("dev") if q.id in used and q.expected == "answer"]
    causes = why_open(known, find, answered)
    text = parts_report(measure(joined, answer, look, log), causes, settings.llm_model)
    log(text)
    if not args.count:
        (EVALS_DIR / "reports" / "open-parts-dev.md").write_text(text, encoding="utf-8", newline="\n")
        log("saved evals/reports/open-parts-dev.md")
    return 0


def unclear(args) -> int:
    """Does the app ask back when a question has several meanings, and only then?"""
    version = load_version("baseline")
    apply_environment(version)
    from app.agent.ask_back import AskBack
    from app.agent.graph import _build_initial_state
    from app.agent.nodes import _ask_back, analyze_and_expand_query, retrieve_and_rerank
    from app.config import settings
    from app.evaluation import experiment
    from app.evaluation.unclear_study import load_marked, measure, unclear_report
    from app.models import QueryInput

    options = {"top_k": experiment.TOP_K, "enable_web_search": False, "enable_semantic_cache": False}
    marked = load_marked([*load_questions("dev"), *load_questions("tools")])
    use_real_models(EVALS_DIR / ".cache")
    experiment.index_corpus(version, load_corpus())

    def search(question: str) -> list:
        state = _build_initial_state(QueryInput(text=question, **options))
        state.update(analyze_and_expand_query(state))
        return retrieve_and_rerank(state)["relevant_chunks"]

    def rule(question: str, passages: list):
        found = _ask_back({**_build_initial_state(QueryInput(text=question, **options)), "relevant_chunks": passages})
        return AskBack(**found["ask_back"]) if found else None

    text = unclear_report(measure(marked, search, rule, reply_to, log), settings.llm_model)
    log(text)
    (EVALS_DIR / "reports" / "unclear-questions.md").write_text(text, encoding="utf-8", newline="\n")
    log("saved evals/reports/unclear-questions.md")
    return 0


def mcp(args) -> int:
    """Does MCP change what the agent's tools return, and how much time does it add?"""
    apply_environment(load_version("agent"))
    from app.config import settings

    dev, tools = load_questions("dev"), load_questions("tools")
    use_real_models(EVALS_DIR / ".cache")
    result = measure_mcp([*dev, *tools][::3], tools[: args.count], load_corpus(), log)  # every third, to save time
    path = EVALS_DIR / "reports" / "mcp-vs-direct.md"
    path.write_text(mcp_report(result, settings.llm_model), encoding="utf-8", newline="\n")
    log(path.read_text(encoding="utf-8"))
    log(f"saved {path.relative_to(ROOT)}")
    return 0


def _need_a_person() -> None:
    # The output too: on Windows the empty device NUL says that it is a terminal
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("This command is for a person at a terminal. An AI agent must not give human labels.")


def review(args) -> int:
    from app.evaluation.labelling import review_questions

    _need_a_person()
    log(str(review_questions(EVALS_DIR / "questions" / f"{args.split}.jsonl")))
    return 0


def candidates(args) -> int:
    from app.evaluation.candidates import CandidateStore, review_candidates

    _need_a_person()
    store = CandidateStore()
    if store.unused:
        log("There are no candidates here. FEEDBACK_CANDIDATES_DB must name the file of the app, and the app only")
        log("writes one with FEEDBACK_CANDIDATES=true. With Docker it is backend/feedback_candidates.sqlite.")
        return 1
    result = review_candidates(store)
    log(f"{result}. Accepted questions are in {store.accepted_file} and still count for nothing.")
    log("Copy the value of `question` as one line into a file in evals/questions, give it a free id, and then run:")
    log("python scripts/evaluate.py validate, and python scripts/evaluate.py review")
    return 0


def label(args) -> int:
    from app.evaluation.labelling import label_answers

    _need_a_person()
    total = label_answers(full_runs(), all_questions(), LABELS_FILE, args.count)
    log(f"{total} answers have a human label. See the agreement with: python scripts/evaluate.py agreement")
    return 0


def agreement(args) -> int:
    from app.evaluation.labelling import majority_labels, measure_agreement, read_labels

    grader = "AI graders" if args.ai else "person"
    if args.ai:
        rows = read_labels(AI_VOTES_FILE)
        labels, undecided = majority_labels(rows)
        three = [row for row in rows if len(row["votes"]) == 3]
        united = sum(len({vote["content"] for vote in row["votes"]}) == 1 for row in three)
        log(f"Three AIs graded {len(three)} answers and gave the same grade for {united}. {undecided} have no majority.")
    else:
        labels = read_labels(LABELS_FILE)
    result = measure_agreement(labels, full_runs(), grader)
    if result is None:
        log("No human labels yet. Start with: python scripts/evaluate.py label")
        return 1
    log(f"The judge compared with {'the' if args.ai else 'a'} {grader}:")
    for part in result["parts"]:
        kappa = "not defined" if part["kappa"] is None else f"{part['kappa']:.2f}"
        log(f"{part['name']}: same label for {part['agree']} of {part['n']} answers, Cohen's kappa {kappa}")
        for pair, count in sorted(part["disagreements"].items()):
            log(f"  {pair}: {count}")
    return 0


def gate(args) -> int:
    """Fast check for CI: built-in substitutes instead of real models, no language model, always the same result."""
    version = load_version("baseline")
    apply_environment(version)
    use_ci_substitutes()
    result = run_version(version, load_questions("dev"), load_corpus(), answers=False, log=log)
    scores = {}
    for key in (*GATE_METRICS, "access_leak"):
        values = [record["scores"][key] for record in result["records"] if key in record["scores"]]
        scores[key] = round(sum(values) / len(values), 4)
    if args.update:
        GATE_FILE.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8", newline="\n")
        log(f"saved {scores}")
        return 0
    expected = json.loads(GATE_FILE.read_text(encoding="utf-8"))
    failed = gate_failures(scores, expected)
    for key, value in scores.items():
        log(f"{key:<20}{value:.4f}   expected {expected[key]:.4f}{'   FAILED' if key in failed else ''}")
    log("Regression gate FAILED" if failed else f"Regression gate passed in {result['seconds']} s")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(function, help_text: str):
        command = commands.add_parser(function.__name__, help=help_text)
        command.set_defaults(function=function)
        return command

    split = {"choices": SPLITS, "default": "dev"}
    add(validate, "check question files against the corpus").add_argument("files", nargs="*", type=Path)
    command = add(compare, "run and judge two versions if needed, and write a report")
    command.add_argument("a", help="the version to compare with, such as baseline")
    command.add_argument("b", help="the new version")
    command.add_argument("--split", **split)
    command.add_argument("--retrieval-only", action="store_true", help="skip the language model; takes a minute or two")
    command.add_argument("--rerun", action="store_true", help="repeat runs that are already saved")
    command = add(run, "run one version and save the results")
    command.add_argument("version")
    command.add_argument("--rerun", action="store_true", help="ask every question again")
    command.add_argument("--split", **split)
    command.add_argument("--retrieval-only", action="store_true")
    command = add(judge, "let the LLM judge grade the answers of a saved run")
    command.add_argument("version")
    command.add_argument("--split", **split)
    command = add(speed, "compare the speed of the agent and the fixed pipeline, taking turns")
    command.add_argument("--count", type=int, default=16, help="number of dev questions")
    command = add(waiting, "measure where the time of an answer goes, such as the wait for the first word")
    command.add_argument("--count", type=int, help="only so many dev questions, and no report")
    command = add(reliability, "ask the agent every tool question several times (pass^k)")
    command.add_argument("--tries", type=int, default=5, help="tries in each of the three ways")
    command.add_argument("--count", type=int, help="only so many questions, and no report")
    command = add(write, "let a model write synthetic questions, and filter the bad ones")
    command.add_argument("--count", type=int, default=80, help="questions to write. With fewer than 60, nothing is saved")
    command = add(cascade, "ask a small model first and a larger one only if needed: cost and right answers")
    command.add_argument("--small", nargs="+", default=["granite4:1b-h", "granite4:350m-h"], help="models to try first")
    command.add_argument("--count", type=int, help="only so many questions, and no report")
    command = add(claims, "split the saved answers into claims: does the search or the model lose the facts?")
    command.add_argument("--count", type=int, help="only so many answers, and no report")
    command = add(context, "add useless passages, move the right one, and count the right answers")
    command.add_argument("--count", type=int, help="only so many questions, and no report")
    command = add(spotlight, "plant orders in documents: do marks around foreign text stop them?")
    command.add_argument("--count", type=int, help="only so many questions, and no report")
    command = add(parts, "join questions: does the app say which part the documents do not answer?")
    command.add_argument("--count", type=int, help="only about so many questions, and no report")
    add(unclear, "does the app ask back when a question has several meanings, and only then?")
    command = add(bias, "check if the judge prefers long, formatted or first answers")
    command.add_argument("--count", type=int, help="only so many questions, and no report")
    add(review, "approve or reject the drafted questions (for a person)").add_argument("--split", **split)
    add(candidates, "turn badly rated questions into test questions, or reject them (for a person)")
    command = add(label, "label answers to check the LLM judge (for a person)")
    command.add_argument("--count", type=int, default=50)
    command = add(agreement, "how well the LLM judge agrees with the human labels")
    command.add_argument("--ai", action="store_true", help="use the grades of other AIs, not of a person")
    command = add(mcp, "compare the agent's tools over MCP with direct calls")
    command.add_argument("--count", type=int, default=26, help="number of agent tasks")
    command = add(gate, "fast regression check for CI")
    command.add_argument("--update", action="store_true", help="save the current scores as the new expectation")

    args = parser.parse_args()
    if args.function in (run, gate) and os.environ.get("PYTHONHASHSEED") != REPEATABLE["PYTHONHASHSEED"]:
        return step(*sys.argv[1:])
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
