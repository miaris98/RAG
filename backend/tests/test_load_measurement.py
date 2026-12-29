"""The load test sends requests at fixed times, no matter if the API keeps up. These are the parts without a network."""

import pytest

from app.evaluation.load import Reply, arrivals, breaking_point, load_report, memory_steps, parts_of_a_search, summarize


def test_requests_arrive_independently_and_the_plan_is_repeatable():
    times = arrivals(rate=20, seconds=100, seed=1)
    assert times == arrivals(rate=20, seconds=100, seed=1) != arrivals(rate=20, seconds=100, seed=2)
    assert times == sorted(times) and 0 < times[0] and times[-1] < 100
    assert 1800 < len(times) < 2200
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert min(gaps) < 0.005 and max(gaps) > 0.2, "real users do not come at even distances"


def test_waiting_counts_from_the_planned_start():
    """If a slow API delays the sending itself, a clock that starts at the sending would hide the wait."""
    late = Reply(planned=1.0, sent=5.0, finished=5.5, ok=True)
    assert late.seconds == 4.5


def test_the_summary_counts_only_answers_in_time_as_good():
    replies = [Reply(0, 0, 1, True)] * 6 + [Reply(0, 0, 3, True)] * 2 + [Reply(0, 0, 0.1, False)] * 2
    found = summarize(replies, seconds=10, goal=2.0)
    assert (found["sent"], found["failed"], found["in_time"]) == (10, 2, 0.6)
    assert found["good_per_second"] == pytest.approx(0.6)
    assert found["p50"] == 1 and found["p95"] == 3, "failed requests have no useful time"


def test_nothing_sent_or_nothing_answered():
    assert summarize([], seconds=10, goal=2)["in_time"] is None
    assert summarize([Reply(0, 0, 9, False)], seconds=10, goal=2)["p95"] is None


def test_the_breaking_point_is_the_last_rate_before_the_first_miss():
    table = [{"rate": 1, "in_time": 1.0}, {"rate": 2, "in_time": 0.96}, {"rate": 4, "in_time": 0.5}, {"rate": 8, "in_time": 0.97}]
    assert breaking_point(table, share=0.95) == 2, "a lucky higher rate does not count"
    assert breaking_point([{"rate": 1, "in_time": 0.2}], share=0.95) is None


def test_the_report_names_both_runs():
    row = {"rate": 1, "sent": 9, "failed": 0, "in_time": 1.0, "good_per_second": 0.9, "p50": 0.5, "p95": 0.9}
    adding = {"search_p95": 1.2, "search_max": 2.0, "health_max": 0.1, "seconds": 12.0, "in_time": 1.0}
    run = {"rates": [row], "adding": adding, "goal": 2.0, "passages": 5160, "cores": 8}
    text = load_report({"before": run, "after": run})
    assert "before" in text and "after" in text and "5,160" in text and "without a language model" in text


def test_the_report_says_which_part_of_a_search_takes_the_time():
    """Spec 003, S01. Steps that run at the same time or inside others would count twice, so the rest is its own line."""
    searches = [{"cross_encoder_ms": 300.0, "dense_search_ms": 20.0, "total_ms": 400.0}, {"cross_encoder_ms": 500.0, "total_ms": 600.0}]
    parts = parts_of_a_search(searches)
    assert parts == {"cross_encoder_ms": 400.0, "dense_search_ms": 10.0, "other": 90.0}
    assert list(parts)[0] == "cross_encoder_ms", "the largest part comes first"
    row = {"rate": 1, "sent": 9, "failed": 0, "in_time": 1.0, "good_per_second": 0.9, "p50": 0.5, "p95": 0.9}
    adding = {"search_p95": 1.2, "search_max": 2.0, "health_max": 0.1, "seconds": 12.0, "in_time": 1.0}
    old = {"rates": [row], "adding": adding, "goal": 2.0, "passages": 5160, "cores": 8}
    memory = memory_steps([("Python and the app", 200.0), ("Search model", 500.0), ("Passages", 900.0)])
    text = load_report({"after": old, "now": {**old, "parts": parts, "memory": memory}})
    assert "| Reranker | 400 ms | 80% |" in text and "| Search model | 300 MB |" in text
    assert "| Together | 900 MB |" in text
    assert "- after: " in text.split("## While")[0].split("The names")[1], "a reader must know what each version is"
    assert "Where the time goes" not in load_report({"after": old}), "the older runs did not measure it"


def test_each_step_of_the_memory_counts_only_what_it_adds():
    assert memory_steps([("a", 100.0), ("b", 350.0), ("c", 340.0)]) == {"a": 100.0, "b": 250.0, "c": -10.0}


@pytest.mark.parametrize("command", ["serve", "measure_budgets", "measure_move", "measure_memory"])
def test_the_app_is_imported_after_the_settings_of_the_evaluation(command):
    """The fault: a check that came later stops the script if the app was imported first, and nobody had run it since."""
    import ast
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts" / "load_test.py"
    found = next(one for one in ast.parse(script.read_text(encoding="utf-8")).body if getattr(one, "name", "") == command)
    settings = min(
        node.lineno for node in ast.walk(found)
        if isinstance(node, ast.Call) and ast.unparse(node.func) in ("index_the_corpus", "ev.apply_environment")
    )  # fmt: skip
    imports = [node for node in ast.walk(found) if isinstance(node, (ast.Import, ast.ImportFrom))]
    names = {node.lineno: node.module if isinstance(node, ast.ImportFrom) else node.names[0].name for node in imports}
    early = [name for line, name in names.items() if line < settings and name.startswith(("app.", "main"))]
    assert not early, f"{command} imports {early} too early"
