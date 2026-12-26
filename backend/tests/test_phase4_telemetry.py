"""Phase 4: every fine-tuning run leaves a complete record, also when it fails."""

import json
import math
import os
import re
from pathlib import Path

import pytest

from finetuning import telemetry
from finetuning.telemetry import Run, clean, home_dir, metrics_text, newest_run, read_lines, summary

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def fake_machine(monkeypatch):
    """CI has no GPU, and a test must not depend on the machine."""
    sample = {"gpu_temperature": 70.0, "gpu_clock_mhz": 1500.0, "gpu_clock_max_mhz": 2100.0, "disk_free_data": 9e10}
    monkeypatch.setattr(telemetry, "sample_machine", lambda home: dict(sample))


def finished_run(home, **config):
    with Run("grader", "trial", seed=3, config=config, inputs={"dataset": "data-1"}, home=home) as run:
        run.plan(2)
        run.step(1, loss=1.5, tokens=100)
        run.step(2, loss=0.5, tokens=120)
        run.evaluation("dev", {"macro_f1": 0.6}, [{"id": "a", "label": "partial", "predicted": "sufficient"}], epoch=1)
        run.result = {"macro_f1": 0.6}
    return run


def test_a_run_records_settings_environment_steps_and_predictions(tmp_path):
    run = finished_run(tmp_path, learning_rate=0.1)
    manifest = json.loads((run.folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "finished" and manifest["result"] == {"macro_f1": 0.6}
    assert manifest["config"] == {"learning_rate": 0.1} and manifest["seed"] == 3
    assert manifest["inputs"] == {"dataset": "data-1"}, "the run must name the data it used"
    assert {"python", "commit", "packages"} <= manifest["environment"].keys()
    assert [s["loss"] for s in read_lines(run.folder / "steps.jsonl")] == [1.5, 0.5]
    assert read_lines(run.folder / "predictions.jsonl")[0]["predicted"] == "sufficient"
    assert [e["event"] for e in read_lines(run.folder / "events.jsonl")][:1] == ["run_started"]


def test_every_line_has_the_run_id_and_a_time(tmp_path):
    run = finished_run(tmp_path)
    for name in ("events", "steps", "system", "evaluations", "predictions"):
        lines = read_lines(run.folder / f"{name}.jsonl")
        assert lines, f"{name}.jsonl is empty"
        assert all(line["run"] == run.id and line["time"] for line in lines)


def test_a_failed_run_keeps_the_error_and_the_console(tmp_path):
    with pytest.raises(ValueError):
        with Run("grader", "broken", seed=0, config={}, home=tmp_path) as run:
            print("before the error")
            raise ValueError("out of memory")
    manifest = json.loads((run.folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    error = [e for e in read_lines(run.folder / "events.jsonl") if e["event"] == "run_failed"][0]
    assert "out of memory" in error["error"] and "Traceback" in error["traceback"]
    assert "before the error" in (run.folder / "console.log").read_text(encoding="utf-8")


def test_a_broken_loss_is_counted_and_the_file_stays_valid_json(tmp_path):
    with Run("grader", "nan", seed=0, config={}, home=tmp_path) as run:
        assert run.step(1, loss=1.0) is True
        assert run.step(2, loss=math.nan) is False, "the caller must be able to stop"
    text = (run.folder / "steps.jsonl").read_text(encoding="utf-8")
    json.loads(text.splitlines()[1], parse_constant=lambda name: pytest.fail(f"{name} is not valid JSON"))
    assert "finetune_broken_losses_total" in metrics_text(run.folder)
    assert re.search(r"^finetune_broken_losses_total\{.*\} 1$", metrics_text(run.folder), re.M)


def test_a_resumed_run_continues_the_same_record(tmp_path):
    first = finished_run(tmp_path)
    with Run("grader", "trial", seed=3, config={}, home=tmp_path, resume=first.id) as again:
        again.step(3, loss=0.4)
    assert again.folder == first.folder
    assert [s["step"] for s in read_lines(first.folder / "steps.jsonl")] == [1, 2, 3]
    assert "run_resumed" in [e["event"] for e in read_lines(first.folder / "events.jsonl")]


def test_the_monitor_sees_a_stalled_and_a_crashed_run(tmp_path):
    """The monitor is its own process, so it notices what the training process can no longer report."""
    run = Run("grader", "live", seed=0, config={}, home=tmp_path)
    run.__enter__()
    try:
        run.step(1, loss=1.0)
        last = telemetry.seconds(read_lines(run.folder / "steps.jsonl")[-1]["time"])
        now = metrics_text(run.folder, now=last + 1)
        assert re.search(r"^finetune_running\{.*\} 1$", now, re.M) and re.search(r"^finetune_crashed\{.*\} 0$", now, re.M)
        later = metrics_text(run.folder, now=last + 600)
        assert re.search(r"^finetune_seconds_since_last_step\{.*\} 600", later, re.M)
        assert re.search(r"^finetune_crashed\{.*\} 1$", later, re.M), "no sign of life for ten minutes"
    finally:
        run.__exit__(None, None, None)
    assert re.search(r"^finetune_crashed\{.*\} 0$", metrics_text(run.folder, now=last + 600), re.M), "it ended normally"


def test_metrics_have_the_format_that_prometheus_reads(tmp_path):
    text = metrics_text(finished_run(tmp_path).folder)
    for line in text.strip().splitlines():
        assert re.fullmatch(r'# TYPE finetune_\w+ (gauge|counter)|finetune_\w+\{(\w+="[^"\\\n]*",?)+\} -?[\d.e+-]+', line), line
    assert 'finetune_loss{' in text and 'drive="data"' in text and 'finetune_macro_f1{' in text


def test_the_newest_run_is_found(tmp_path):
    finished_run(tmp_path)
    second = finished_run(tmp_path)
    assert newest_run(tmp_path) == second.folder
    assert newest_run(tmp_path / "empty") is None


def test_public_summaries_hold_no_paths_or_user_names(tmp_path):
    private = str(Path.home() / "models" / "x.bin")
    assert Path.home().name not in clean(private) and clean(private).endswith("x.bin")
    text = json.dumps(summary(finished_run(tmp_path, model=private, folder=str(tmp_path)).folder))
    assert Path.home().name not in text and str(tmp_path) not in text
    assert not re.search(r"[A-Za-z]:[\\/]|/home/|/Users/", text)


def test_the_folder_comes_from_one_setting(monkeypatch, tmp_path):
    monkeypatch.delenv("FINETUNE_HOME", raising=False)
    with pytest.raises(SystemExit, match="FINETUNE_HOME"):
        home_dir()
    monkeypatch.setenv("FINETUNE_HOME", str(tmp_path))
    assert home_dir() == tmp_path
    for path in [*(REPO_ROOT / "backend" / "finetuning").glob("*.py"), REPO_ROOT / "scripts" / "finetune.py"]:
        if path.exists():
            assert not re.search(r"[\"'][A-Za-z]:[\\/]", path.read_text(encoding="utf-8")), f"{path.name} holds a drive path"


def test_a_short_run_does_not_hide_a_training_that_is_still_running(tmp_path):
    """Otherwise the dashboard and the alerts would lose the training as soon as something else starts."""
    from finetuning.telemetry import newest_run

    for name, started, status in (("old", "1", "finished"), ("training", "2", "running"), ("short", "3", "finished")):
        folder = tmp_path / "runs" / name
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps({"started": started, "status": status}), encoding="utf-8")
        (folder / "system.jsonl").write_text("{}\n", encoding="utf-8")
    assert newest_run(tmp_path).name == "training"
    os.utime(tmp_path / "runs" / "training" / "system.jsonl", (0, 0))
    assert newest_run(tmp_path).name == "short", "it was killed long ago"
    os.utime(tmp_path / "runs" / "training" / "system.jsonl")
    (tmp_path / "runs" / "training" / "manifest.json").write_text('{"started": "2", "status": "finished"}', encoding="utf-8")
    assert newest_run(tmp_path).name == "short"
