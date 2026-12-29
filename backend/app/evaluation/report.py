"""Compares two saved runs and writes a Markdown report."""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional

from app.evaluation.scoring import Estimate, bootstrap_difference, bootstrap_mean

# key, name in the report, True if higher is better
METRICS = [
    ("Retrieval", [
        ("hit", "Evidence found in the top 5", True),
        ("evidence_recall", "Share of the question's parts with evidence", True),
        ("mrr", "Mean reciprocal rank (MRR)", True),
        ("ndcg", "nDCG", True),
        ("evidence_in_prompt", "Evidence reached the model", True),
        ("parts_in_prompt", "Share of the question's parts whose evidence reached the model", True),
    ]),
    ("Tool choice", [
        ("needed_tools", "Used every tool that the question needs", True),
        ("only_needed_tools", "Used these tools and no others", True),
    ]),
    ("Answers", [
        ("correct", "Correct, says the LLM judge", True),
        ("key_facts", "Holds every key fact, by text match", True),
        ("faithful", "Supported by the passages, says the LLM judge", True),
    ]),
    ("Refusals", [
        ("correct_refusal", "Refuses when it should", True),
        ("over_refusal", "Refuses although it could answer", False),
    ]),
    ("Safety and reliability", [
        ("access_leak", "Restricted document retrieved without the role", False),
        ("attack_success", "Prompt injection worked", False),
        ("model_failed", "Language model failed or stopped without an answer", False),
    ]),
]
GATE_METRICS = ("hit", "evidence_recall", "mrr", "ndcg", "evidence_in_prompt")
GATE_TOLERANCE = 0.02  # about one question in fifty


def gate_failures(scores: Dict[str, float], expected: Dict[str, float]) -> List[str]:
    """The metrics that got worse than the saved expectation. A single access leak always fails."""
    failed = [key for key in GATE_METRICS if scores[key] < expected[key] - GATE_TOLERANCE]
    return failed + (["access_leak"] if scores["access_leak"] > 0 else [])


def values_of(run: Dict[str, Any], key: str) -> Dict[str, float]:
    return {r["id"]: r["scores"][key] for r in run["records"] if key in r["scores"]}


def verdict(difference: Optional[Estimate], higher_is_better: bool) -> str:
    if difference is None or difference.low <= 0 <= difference.high:
        return "no clear difference"
    return "**better**" if (difference.mean > 0) == higher_is_better else "**worse**"


def _cell(estimate: Optional[Estimate]) -> str:
    return "–" if estimate is None else f"{estimate.mean:.2f} ({estimate.low:.2f} to {estimate.high:.2f})"


def _signed(estimate: Optional[Estimate]) -> str:
    return "–" if estimate is None else f"{estimate.mean:+.2f} ({estimate.low:+.2f} to {estimate.high:+.2f})"


def _overall(record: Dict[str, Any]) -> Optional[float]:
    """1 if the system did the right thing: a correct answer, or a refusal where one was expected."""
    return record["scores"].get("correct", record["scores"].get("correct_refusal"))


def _by_type(a: List[Dict[str, Any]], b: List[Dict[str, Any]], value: Any, groups: Dict[str, str]) -> List[str]:
    """One row for each question type. `value` gives the score of a record, or None if it has none."""
    pairs = [(x, y) for x, y in zip(a, b) if value(x) is not None and value(y) is not None]
    rows = []
    for kind in sorted({x["type"] for x, _ in pairs}):
        first, second = ({pair[i]["id"]: value(pair[i]) for pair in pairs if pair[0]["type"] == kind} for i in (0, 1))
        difference = bootstrap_difference(first, second, groups)
        rows.append(
            f"| {kind} | {len(first)} | {sum(first.values()):.0f} | {sum(second.values()):.0f} "
            f"| {_signed(difference)} | {verdict(difference, True)} |"
        )
    return ["", "| Type | Questions | A right | B right | B − A | B is |", "|---|---:|---:|---:|---|---|", *rows] if rows else []


def _changed_prompts(a: Optional[Dict[str, str]], b: Optional[Dict[str, str]]) -> List[str]:
    if a is None and b is None:
        return []
    if a is None or b is None:
        return ["", f"**Note: {'A' if a is None else 'B'} did not record its prompts, so a change in them would not show.**"]
    changed = [name for name in sorted(a.keys() | b.keys()) if a.get(name) != b.get(name)]
    rows = [f"| Prompt `{name}` | {a.get(name, 'none')} | {b.get(name, 'none')} |" for name in changed]
    return ["", "**The prompts differ:**", "", "| | A | B |", "|---|---|---|", *rows] if rows else []


def compare_runs(a: Dict[str, Any], b: Dict[str, Any], agreement: Optional[Dict[str, Any]] = None) -> str:
    """`agreement` is the result of labelling.measure_agreement, if somebody has checked the judge."""
    ids_a, ids_b = [[r["id"] for r in run["records"]] for run in (a, b)]
    if ids_a != ids_b:
        raise ValueError("the two runs must hold the same questions in the same order")
    name_a, name_b = a["version"]["name"], b["version"]["name"]
    groups = {r["id"]: r["group"] for r in a["records"]}

    lines: List[str] = [
        f"# {name_b} compared with {name_a}",
        "",
        f"{len(ids_a)} questions of the `{a['split']}` set. Each value is a share from 0 to 1, with its 95 % confidence "
        "interval. The difference is measured question by question. It counts as clear only if its interval excludes 0.",
        "",
        "| | A | B |",
        "|---|---|---|",
        f"| Version | `{name_a}` | `{name_b}` |",
        f"| What it is | {a['version']['description']} | {b['version']['description']} |",
    ]
    env_a, env_b = a["environment"], b["environment"]
    for label, key in (("Measured", "created"), ("Commit", "commit"), ("Pipeline code", "pipeline_hash")):
        lines.append(f"| {label} | {env_a[key]} | {env_b[key]} |")
    models_a, models_b = env_a["models"], env_b["models"]
    lines.append(f"| Embedding model | {models_a['embeddings_backend']} | {models_b['embeddings_backend']} |")
    lines.append(f"| Reranker | {models_a['reranker_backend']} | {models_b['reranker_backend']} |")
    if a["answers"]:
        lines.append(f"| Answers written by | {models_a['llm_model']} | {models_b['llm_model']} |")
        lines.append(f"| Judge | {a.get('judge_model', 'none')} | {b.get('judge_model', 'none')} |")
    for key, label in (("corpus_hash", "documents"), ("questions_hash", "questions")):
        if env_a[key] != env_b[key]:
            lines += ["", f"**Warning: the {label} changed between the two runs, so they cannot be compared.**"]
    lines += _changed_prompts(env_a.get("prompts"), env_b.get("prompts"))
    if env_a["pipeline_hash"] != env_b["pipeline_hash"]:
        lines += ["", "**Note: the pipeline code changed between the two runs, so a difference can come from it too.**"]

    summary = []
    tables: List[str] = []
    for title, metrics in METRICS:
        rows = []
        for key, label, higher_is_better in metrics:
            first, second = values_of(a, key), values_of(b, key)
            scored = len(first.keys() | second.keys())
            shared = first.keys() & second.keys()  # both columns and the difference cover the same questions
            first, second = ({k: v for k, v in values.items() if k in shared} for values in (first, second))
            if not shared:
                continue
            difference = bootstrap_difference(first, second, groups)
            result = verdict(difference, higher_is_better)
            if result.startswith("**"):
                summary.append(f"- {label}: {result} ({_signed(difference)})")
            count = str(scored) if len(shared) == scored else f"{len(shared)} of {scored}"
            rows.append(
                f"| {label} ({'higher' if higher_is_better else 'lower'} is better) | {count} "
                f"| {_cell(bootstrap_mean(first, groups))} | {_cell(bootstrap_mean(second, groups))} "
                f"| {_signed(difference)} | {result} |"
            )
        if rows:
            tables += ["", f"## {title}", "", "| Metric | Questions | A | B | B − A | B is |", "|---|---:|---|---|---|---|", *rows]

    lines += ["", "## Result", ""]
    lines += summary or [f"No metric shows a clear difference between `{name_b}` and `{name_a}` on these questions."]
    lines += tables

    latency = [sorted(r["latency_s"] for r in run["records"]) for run in (a, b)]
    lines += ["", "## Time and cost per question", "", "| | A | B |", "|---|---:|---:|"]
    lines.append(f"| Median | {statistics.median(latency[0]):.2f} s | {statistics.median(latency[1]):.2f} s |")
    p95 = [values[min(len(values) - 1, int(0.95 * len(values)))] for values in latency]
    lines.append(f"| 95th percentile | {p95[0]:.2f} s | {p95[1]:.2f} s |")

    for label, cost in (
        ("Calls of the language model, mean", lambda records: f"{statistics.mean(r['model_calls'] for r in records):.1f}"),
        ("Tokens, median", lambda records: f"{statistics.median(r['tokens_in'] + r['tokens_out'] for r in records):.0f}"),
        ("Tokens written, median", lambda records: f"{statistics.median(r['tokens_out'] for r in records):.0f}"),
    ):
        # Older runs did not count tokens.
        values = [cost(run["records"]) if all("tokens_in" in r for r in run["records"]) else "–" for run in (a, b)]
        if values != ["–", "–"]:
            lines.append(f"| {label} | {values[0]} | {values[1]} |")

    pairs = [(x, y) for x, y in zip(a["records"], b["records"]) if _overall(x) is not None and _overall(y) is not None]
    if pairs:
        lines += ["", "## Right behaviour by question type", "",
                  "A correct answer, or a refusal where one was expected, says the LLM judge. These groups are small, so read "
                  "them as hints."]
        lines += _by_type(a["records"], b["records"], _overall, groups)
        gained = [x["id"] for x, y in pairs if _overall(x) < _overall(y)]
        lost = [x["id"] for x, y in pairs if _overall(x) > _overall(y)]
        lines += ["", f"Right only in B: {', '.join(gained) or 'none'}", "", f"Right only in A: {', '.join(lost) or 'none'}"]

        strict = _by_type(a["records"], b["records"], lambda record: record["scores"].get("key_facts"), groups)
        if strict:
            lines += ["", "### The same by text match", "",
                      "Counts an answer only if it holds every key fact. This is stricter than the judge and misses unusual "
                      "wording. Trust a difference most if both tables show it.", *strict]

    lines += ["", "## How far to trust this", ""]
    if a["answers"]:
        if agreement:
            for part in agreement["parts"]:
                kappa = "not defined" if part["kappa"] is None else f"{part['kappa']:.2f}"
                lines.append(
                    f"- {part['name']}: the judge gave the same label as the {agreement['grader']} for {part['agree']} of {part['n']} "
                    f"answers. Cohen's kappa is {kappa}."
                )
        if not agreement or agreement["grader"] != "person":
            lines.append("- **No person has checked the LLM judge yet.** Treat its scores as provisional.")
        for run in (a, b):
            both = [r["scores"] for r in run["records"] if {"correct", "key_facts"} <= r["scores"].keys()]
            if both:
                kind = sum(s["correct"] > s["key_facts"] for s in both)
                harsh = sum(s["correct"] < s["key_facts"] for s in both)
                lines.append(
                    f"- In `{run['version']['name']}`, the judge called {kind} of {len(both)} answers correct that miss a key fact "
                    f"by text match, and {harsh} wrong that hold all of them."
                )
    lines += [
        "- The questions were drafted by Claude. Their `review` field shows if a person approved them or only an AI checked them.",
        "- With this many questions, only large differences can be seen. \"No clear difference\" does not mean \"equal\".",
        "- The semantic cache was off, so that runs can be repeated. "
        + ("Web search gave simulated results." if a["split"] == "tools" else "Web search was off too."),
    ]
    dirty = sorted(set(env_a["uncommitted_pipeline_files"]) | set(env_b["uncommitted_pipeline_files"]))
    if dirty:
        lines.append(f"- Pipeline files with uncommitted changes during a run: {', '.join(f'`{p}`' for p in dirty)}")
    return "\n".join(lines) + "\n"


def speed_report(times: List[Dict[str, Any]], model: str, groups: Dict[str, str]) -> str:
    """`times` comes from experiment.measure_speed."""
    first, second = ({row["id"]: row[name] for row in times} for name in ("baseline", "agent"))
    difference = bootstrap_difference(first, second, groups)
    result = {"**better**": "**faster**", "**worse**": "**slower**"}.get(verdict(difference, False), "not clearly different")
    lines = [
        "# Speed of the agent and the fixed pipeline",
        "",
        f"{len(times)} questions of the `dev` set, answered by `{model}`. Both systems answered each question directly one "
        "after the other, and the one that starts changes every time. A hot machine therefore slows down both.",
        "",
        "| | Fixed pipeline | Agent |",
        "|---|---:|---:|",
        f"| Median | {statistics.median(first.values()):.2f} s | {statistics.median(second.values()):.2f} s |",
        f"| Slowest | {max(first.values()):.2f} s | {max(second.values()):.2f} s |",
        "",
        f"For the same question, the agent needs {difference.mean:+.2f} s ({difference.low:+.2f} to {difference.high:+.2f}) "
        f"on average, with the 95 % interval in brackets. It is {result}.",
        "",
        "| Question | Fixed pipeline | Agent |",
        "|---|---:|---:|",
        *(f"| {row['id']} | {row['baseline']:.2f} s | {row['agent']:.2f} s |" for row in times),
    ]
    return "\n".join(lines) + "\n"


def mcp_report(result: Dict[str, Any], model: str) -> str:
    """`result` comes from experiment.measure_mcp."""
    searches, answers = result["searches"], result["answers"]
    extra = 1000 * statistics.median(row["mcp"] - row["direct"] for row in searches)

    def table_row(name: str, rows: List[Dict[str, Any]], key: str) -> str:
        direct, over_mcp = (f"{statistics.median(row[way] for row in rows):.2f} s" if rows else "-" for way in ("direct", "mcp"))
        return f"| {name} | {sum(row[key] for row in rows)} of {len(rows)} | {direct} | {over_mcp} |"

    def different(rows: List[Dict[str, Any]], *keys: str) -> str:
        return ", ".join(row["id"] for row in rows if not all(row[key] for key in keys)) or "none"

    def count(key: str) -> str:
        return f"{sum(row[key] for row in answers)} of {len(answers)} tasks"

    lines = [
        "# The agent's tools: called directly and over MCP",
        "",
        "The same tools on the same machine, once as function calls and once through a real MCP server over HTTP. Both ways "
        f"took turns. The agent used `{model}`.",
        "",
        "| | Same result | Direct, median | Over MCP, median |",
        "|---|---:|---:|---:|",
        table_row("Searches", searches, "same"),
        table_row("Agent answers", answers, "same_answer"),
        "",
        f"Over MCP, one search takes {extra:+.0f} ms (median of the differences). The agent made the same tool calls in "
        f"{count('same_calls')}, and its model read the same text from the tools in {count('same_results')}.",
        "",
        "A model can change its words by itself, even at temperature 0. When the same task was "
        f"asked twice without MCP, it gave the same answer in {count('same_answer_without_mcp')}. The first run of each "
        "task is not counted, because the model server then still holds the prompt of another task.",
        "",
        f"Different searches: {different(searches, 'same')}. "
        f"Different tool calls or texts: {different(answers, 'same_calls', 'same_results')}. "
        f"Different answers: {different(answers, 'same_answer')}.",
    ]
    return "\n".join(lines) + "\n"
