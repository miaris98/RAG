"""Complete records of fine-tuning runs: settings, every step, the machine, every prediction and every error.

A run writes plain files into its own folder. A separate monitor process turns them into metrics for Prometheus, so a
training process that hangs or dies still shows up. Nothing is sent to an outside service.
"""

from __future__ import annotations

import csv
import ctypes
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_SECONDS = 5
SILENT_SECONDS = 60  # a running process writes a sample every 5 s, so after a minute without one it is dead
PACKAGES = (
    "torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate", "datasets", "sentence-transformers", "numpy",
)  # fmt: skip
GPU_FIELDS = {
    "temperature.gpu": "gpu_temperature",
    "clocks.sm": "gpu_clock_mhz",
    "clocks.max.sm": "gpu_clock_max_mhz",
    "power.draw": "gpu_power_watts",
    "utilization.gpu": "gpu_utilization_percent",
    "memory.used": "gpu_memory_used_mib",
    "memory.total": "gpu_memory_total_mib",
}


def home_dir() -> Path:
    """The folder for models, data and logs. It needs up to 20 GB, so the user chooses the drive."""
    value = os.environ.get("FINETUNE_HOME", "").strip()
    if not value:
        raise SystemExit("Set the environment variable FINETUNE_HOME to a folder on a drive with at least 20 GB free.")
    return Path(value)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def seconds(time: str) -> float:
    return datetime.fromisoformat(time).timestamp()


def _run_quietly(*command: str) -> str:
    try:
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=10, **flags)
        return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _free_memory() -> Optional[float]:
    if os.name == "nt":

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in ("total", "free", "a", "b", "c", "d", "e")
            ]

        status = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return float(status.free)
    try:
        return float(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024
    except (OSError, TypeError):
        return None


def sample_machine(home: Path) -> Dict[str, float]:
    """The state of the machine now. A value that cannot be read is left out, not guessed."""
    sample: Dict[str, Optional[float]] = {"ram_free": _free_memory()}
    for name, folder in (("disk_free_data", home), ("disk_free_system", REPO_ROOT)):
        try:
            sample[name] = float(shutil.disk_usage(folder).free)
        except OSError:  # the external drive was unplugged
            sample[name] = 0.0
    query = _run_quietly("nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits")
    for row in csv.reader(query.splitlines()[:1]):
        for name, value in zip(GPU_FIELDS.values(), row):
            try:
                sample[name] = float(value)
            except ValueError:  # the driver answers [N/A] for a value that this GPU does not report
                pass
    return {name: value for name, value in sample.items() if value is not None}


def describe_environment() -> Dict[str, Any]:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "python": platform.python_version(),
        "system": f"{platform.system()} {platform.release()}",
        "gpu": _run_quietly("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"),
        "commit": _run_quietly("git", "rev-parse", "--short", "HEAD"),
        "uncommitted_files": _run_quietly("git", "diff", "--name-only", "HEAD").splitlines(),
        "packages": packages,
    }


def _plain(value: Any) -> Any:
    """JSON has no NaN or infinity, so they become text."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(item) for item in value]
    return value if isinstance(value, (str, int, float, bool, type(None))) else str(value)


def read_lines(path: Path, last: Optional[int] = None) -> List[Dict[str, Any]]:
    """Reads a log. A line that is still being written is skipped."""
    if not path.exists():
        return []
    rows = []
    lines = path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    for line in lines[-last:] if last else lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


class _Tee:
    """Shows the output as usual and also keeps it in a file."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text: str) -> int:
        self.file.write(text)
        self.file.flush()
        return self.stream.write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


class Run:
    """Records one run. Use it with `with`, so that an error is recorded too."""

    def __init__(
        self,
        kind: str,
        name: str,
        seed: int,
        config: Dict[str, Any],
        inputs: Optional[Dict[str, Any]] = None,
        home: Optional[Path] = None,
        resume: Optional[str] = None,
    ):
        self.home = home or home_dir()
        self.id = resume or f"{kind}-{name}-s{seed}-{datetime.now():%Y%m%d-%H%M%S-%f}"[:-3]
        self.folder = self.home / "runs" / self.id
        self.resumed = resume is not None
        self.result: Dict[str, Any] = {}
        self.outputs: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.manifest: Dict[str, Any] = {
            "run": self.id, "kind": kind, "name": name, "seed": seed, "status": "running", "started": _now(),
            "config": config, "inputs": inputs or {},
        }  # fmt: skip
        if self.resumed:
            if not (self.folder / "manifest.json").exists():
                raise SystemExit(f"There is no run {resume} to resume.")
            self.manifest = {**json.loads((self.folder / "manifest.json").read_text(encoding="utf-8")), "status": "running"}

    def __enter__(self) -> "Run":
        self.folder.mkdir(parents=True, exist_ok=self.resumed)
        self.manifest["environment"] = describe_environment()
        self._save()
        self._console = open(self.folder / "console.log", "a", encoding="utf-8", errors="replace")
        self._streams = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(sys.stdout, self._console), _Tee(sys.stderr, self._console)
        self.event("run_resumed" if self.resumed else "run_started")
        self._sample()
        self._sampler = threading.Thread(target=self._watch_machine, daemon=True)
        self._sampler.start()
        return self

    def __exit__(self, kind, error, trace) -> None:
        self._stop.set()
        self._sampler.join(timeout=15)
        if error is None:
            self.event("run_finished", result=self.result)
        else:
            text = "".join(traceback.format_exception(kind, error, trace))
            self.event("run_failed", error=f"{kind.__name__}: {error}", traceback=text)
            self._console.write(text)
        self.manifest.update(
            status="failed" if error else "finished", ended=_now(), result=_plain(self.result), outputs=_plain(self.outputs)
        )
        self._save()
        sys.stdout, sys.stderr = self._streams
        self._console.close()

    def _save(self) -> None:
        path = self.folder / "manifest.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(_plain(self.manifest), indent=1, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def _write(self, name: str, rows: Iterable[Dict[str, Any]]) -> None:
        text = "".join(
            json.dumps({"time": _now(), "run": self.id, **_plain(row)}, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
        )
        with self._lock, open(self.folder / f"{name}.jsonl", "a", encoding="utf-8") as file:
            file.write(text)

    def _sample(self) -> None:
        self._write("system", [sample_machine(self.home)])

    def _watch_machine(self) -> None:
        while not self._stop.wait(SAMPLE_SECONDS):
            try:
                self._sample()
            except OSError:  # a full or missing drive must not end the training by itself
                pass

    def plan(self, steps: int) -> None:
        """Says how many steps are planned, so that the monitor can show the progress."""
        self.manifest["planned_steps"] = steps
        self._save()

    def event(self, name: str, **fields: Any) -> None:
        self._write("events", [{"event": name, **fields}])

    def step(self, number: int, **values: Any) -> bool:
        """Records one step. Returns False if the loss is broken, so that the caller can stop."""
        self._write("steps", [{"step": number, **values}])
        loss = values.get("loss")
        broken = isinstance(loss, float) and not math.isfinite(loss)
        if broken:
            self.event("broken_loss", step=number, loss=loss)
        return not broken

    def evaluation(self, dataset: str, metrics: Dict[str, Any], predictions: List[Dict[str, Any]], **fields: Any) -> None:
        """Records the scores, and each single prediction behind them."""
        self._write("evaluations", [{"set": dataset, **fields, **metrics}])
        self._write("predictions", [{"set": dataset, **fields, **row} for row in predictions])


def newest_run(home: Path) -> Optional[Path]:
    """The newest run that is still running, or else the newest one. A run that was killed counts for one more hour."""

    def order(path: Path) -> Tuple[bool, str]:
        manifest, log = json.loads(path.read_text(encoding="utf-8")), path.parent / "system.jsonl"
        active = manifest["status"] == "running" and log.exists() and time.time() - log.stat().st_mtime < 3600
        return active, manifest["started"]

    manifests = list((home / "runs").glob("*/manifest.json"))
    return max(manifests, key=order).parent if manifests else None


STEP_GAUGES = (
    "loss", "learning_rate", "grad_norm", "seconds", "tokens", "gpu_memory_peak_mib", "gpu_memory_reserved_mib", "accuracy",
)  # fmt: skip


def metrics_text(folder: Path, now: Optional[float] = None) -> str:
    """The state of one run in the text format of Prometheus."""
    now = now if now is not None else datetime.now(timezone.utc).timestamp()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    steps, samples = read_lines(folder / "steps.jsonl"), read_lines(folder / "system.jsonl", last=2)
    running = manifest["status"] == "running"
    signs = [seconds(row["time"]) for row in (steps[-1:] + samples[-1:])] or [seconds(manifest["started"])]
    last_step = seconds(steps[-1]["time"]) if steps else seconds(manifest["started"])
    values: List[tuple] = [
        ("running", {}, float(running)),
        ("failed", {}, float(manifest["status"] == "failed")),
        ("crashed", {}, float(running and now - max(signs) > SILENT_SECONDS)),
        ("planned_steps", {}, manifest.get("planned_steps")),
        ("broken_losses_total", {}, sum(isinstance(row.get("loss"), str) for row in steps)),
        ("seconds_since_last_step", {}, round(now - last_step, 1) if running else 0),
    ]
    if steps:
        values.append(("step", {}, steps[-1]["step"]))
        values += [(name if name == "loss" else f"step_{name}", {}, steps[-1].get(name)) for name in STEP_GAUGES]
    for name, value in (samples[-1] if samples else {}).items():
        if name.startswith("disk_free_"):
            values.append(("disk_free_bytes", {"drive": name.removeprefix("disk_free_")}, value))
        elif name not in ("time", "run"):
            values.append((name, {}, value))
    newest = {row["set"]: row for row in read_lines(folder / "evaluations.jsonl")}
    for dataset, row in newest.items():
        values += [(name, {"set": dataset}, row.get(name)) for name in ("macro_f1", "accuracy", "loss_eval", "mrr")]

    labels = {"run": manifest["run"], "kind": manifest["kind"]}
    lines, typed = [], set()
    for name, extra, value in sorted(values, key=lambda item: item[0]):
        if not isinstance(value, (int, float)):  # not measured in this run, or a broken loss
            continue
        if name not in typed:
            typed.add(name)
            lines.append(f"# TYPE finetune_{name} {'counter' if name.endswith('_total') else 'gauge'}")
        text = ",".join(f'{key}="{re.sub(r"[^\w./:-]", "_", str(item))}"' for key, item in {**labels, **extra}.items())
        lines.append(f"finetune_{name}{{{text}}} {value:.10g}")
    return "\n".join(lines) + "\n"


def clean(text: str) -> str:
    """Takes folders and the user's name out of a text, for files that go into the public repository."""
    text = re.sub(r"(?:[A-Za-z]:|/home|/Users|/mnt|/tmp|/var)[\\/][^\s\"',;]*[\\/]", "…/", text)
    return re.sub(rf"(?<!\w){re.escape(Path.home().name)}(?!\w)", "…", text, flags=re.I)


def _clean_all(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _clean_all(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_all(item) for item in value]
    return clean(value) if isinstance(value, str) else value


def summary(folder: Path) -> Dict[str, Any]:
    """A short public record of a run: what was done, what it cost and what came out."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    steps, samples = read_lines(folder / "steps.jsonl"), read_lines(folder / "system.jsonl")

    def highest(rows: List[Dict[str, Any]], name: str) -> Optional[float]:
        return max((row[name] for row in rows if isinstance(row.get(name), (int, float))), default=None)

    times = sorted(row["seconds"] for row in steps if "seconds" in row)
    return _clean_all(
        {
            **{key: manifest.get(key) for key in ("run", "kind", "name", "seed", "status", "started", "ended")},
            **{key: manifest.get(key) for key in ("config", "inputs", "environment", "result", "outputs")},
            "cost": {
                "steps": len(steps),
                "median_step_seconds": times[len(times) // 2] if times else None,
                "gpu_memory_peak_mib": highest(steps, "gpu_memory_peak_mib"),
                "gpu_temperature_max": highest(samples, "gpu_temperature"),
            },
            "evaluations": [
                {key: value for key, value in row.items() if key not in ("time", "run")}
                for row in read_lines(folder / "evaluations.jsonl")
            ],
        }
    )
