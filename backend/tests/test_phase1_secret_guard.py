"""Phase 1: AI agents and commits must not read, print or store API keys."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARD = REPO_ROOT / ".claude" / "hooks" / "guard_secrets.py"

# Built from pieces, so that this file does not hold anything that looks like a key.
ANTHROPIC_KEY = "sk-" + "ant-api03-" + "Ab3dE6gH9jK2mN5pQ8sT" * 2
GITHUB_KEY = "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0" * 2
AWS_KEY = "AK" + "IA" + "Q7RZ2MPLW4XVT9KD"
PRIVATE_KEY = "-----BEGIN " + "PRIVATE KEY-----\nMIIEvQ"


@pytest.fixture(scope="module")
def guard():
    spec = importlib.util.spec_from_file_location("guard_secrets", GUARD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "tool, tool_input",
    [
        ("Read", {"file_path": r"C:\work\RAG\.env"}),
        ("Read", {"file_path": "/work/RAG/.env.local"}),
        ("Read", {"file_path": "/home/me/.ssh/id_ed25519"}),
        ("Read", {"file_path": "/home/me/.claude/.credentials.json"}),
        ("Write", {"file_path": "deploy/server.pem", "content": "x"}),
        ("Grep", {"pattern": "KEY", "path": ".env"}),
        ("Grep", {"pattern": "KEY", "glob": ".env*"}),
        ("Glob", {"pattern": "secrets/**"}),
        ("Bash", {"command": "cat .env"}),
        ("Bash", {"command": "cd backend && head -5 ../.env"}),
        ("Bash", {"command": "echo $(cat .env)"}),
        ("Bash", {"command": "python -c \"print(open('.env').read())\""}),
        ("Bash", {"command": "python - <<'PY'\nprint(open('.env').read())\nPY"}),
        ("Bash", {"command": "set -a; source .env; set +a"}),
        ("PowerShell", {"command": r"Get-Content .\.env"}),
        ("Bash", {"command": "env"}),
        ("Bash", {"command": "env | sort"}),
        ("Bash", {"command": "printenv LLM_API_KEY"}),
        ("Bash", {"command": 'echo "$LLM_API_KEY"'}),
        ("PowerShell", {"command": "Get-ChildItem Env:"}),
        ("PowerShell", {"command": "Write-Output $env:LLM_API_KEY"}),
        ("Bash", {"command": "gh auth token"}),
        ("Bash", {"command": "docker compose config"}),
        ("Bash", {"command": "cat --env-file .env .env"}),
        ("Bash", {"command": "git commit --no-verify -m x"}),
        ("Bash", {"command": "git commit -nm x"}),
        ("Bash", {"command": "SKIP=gitleaks git commit -m x"}),
        ("Bash", {"command": "git -c core.hooksPath=/dev/null commit -m x"}),
        ("Bash", {"command": "git config --unset core.hooksPath"}),
        ("Bash", {"command": "git add -f .env"}),
        ("Write", {"file_path": "app.py", "content": f"key = '{ANTHROPIC_KEY}'"}),
        ("Edit", {"file_path": "app.py", "old_string": "a", "new_string": GITHUB_KEY}),
        ("Bash", {"command": f"curl -H 'x-api-key: {ANTHROPIC_KEY}' localhost"}),
        ("Write", {"file_path": "a.txt", "content": AWS_KEY}),
        ("Write", {"file_path": "a.txt", "content": PRIVATE_KEY}),
        ("mcp__docs__create", {"body": {"text": [GITHUB_KEY]}}),
    ],
)
def test_guard_blocks_secret_access(guard, tool, tool_input):
    reason = guard.find_problem(tool, tool_input)
    assert reason
    for key in (ANTHROPIC_KEY, GITHUB_KEY, AWS_KEY):
        assert key not in reason, "the message must never repeat the key"


@pytest.mark.parametrize(
    "tool, tool_input",
    [
        ("Read", {"file_path": ".env.example"}),
        ("Read", {"file_path": "backend/app/config.py"}),
        ("Read", {"file_path": "backend/tests/test_todo_p4_4_zero_trust_and_secrets.py"}),
        ("Write", {"file_path": ".gitignore", "content": ".env\n.env.*\n!.env.example\n*.pem\nsecrets/\n"}),
        ("Grep", {"pattern": r"os\.getenv\(", "path": "backend"}),
        ("Bash", {"command": "cp .env.example /tmp/x"}),
        ("Bash", {"command": "ls -la .env"}),
        ("Bash", {"command": "git check-ignore -v .env"}),
        ("Bash", {"command": "test -f .env && echo present"}),
        ("Bash", {"command": "git commit -m 'docs: explain how to use .env'"}),
        ("Bash", {"command": "cat > README.md <<'EOF2'\nCopy .env.example to .env and add your key.\nEOF2"}),
        ("Bash", {"command": "env PYTHONPATH=backend python -m pytest"}),
        ("Bash", {"command": "LLM_API_KEY=ollama python scripts/evaluate.py run"}),
        ("Bash", {"command": "git config core.hooksPath .githooks"}),
        ("Bash", {"command": "grep -n environment docker-compose.yml"}),
        ("Bash", {"command": "docker compose --env-file .env up -d"}),
        ("Bash", {"command": "docker compose config --quiet"}),
        ("PowerShell", {"command": r"python -m uvicorn main:app --env-file ..\.env"}),
        ("PowerShell", {"command": "Get-ChildItem backend"}),
        ("Write", {"file_path": ".env.example", "content": "ANTHROPIC_API_KEY=sk-ant-your-key-here-xxxxxxxxxxxxxxxx"}),
        ("Edit", {"file_path": "app.py", "old_string": ANTHROPIC_KEY, "new_string": "os.environ['LLM_API_KEY']"}),
    ],
)
def test_guard_allows_normal_work(guard, tool, tool_input):
    assert guard.find_problem(tool, tool_input) is None


def _run(stdin: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(GUARD)], input=stdin, capture_output=True, text=True, timeout=30)


def test_guard_answers_in_the_hook_format():
    denied = _run(json.dumps({"tool_name": "Read", "tool_input": {"file_path": ".env"}}))
    decision = json.loads(denied.stdout)["hookSpecificOutput"]
    assert denied.returncode == 0
    assert (decision["hookEventName"], decision["permissionDecision"]) == ("PreToolUse", "deny")

    allowed = _run(json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}}))
    assert (allowed.returncode, allowed.stdout) == (0, "")


def test_guard_blocks_when_it_cannot_read_its_input():
    assert _run("not json").returncode == 2


def test_agent_settings_enable_the_guard_and_deny_secret_files():
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    [entry] = settings["hooks"]["PreToolUse"]
    [hook] = entry["hooks"]
    assert entry["matcher"] == "*"
    assert "guard_secrets.py" in hook["command"]
    assert hook["onFailure"] == "block"
    for rule in ("Read(./.env)", "Read(./.env.*)", "Read(./secrets/**)", "Read(*.pem)", "Read(~/.ssh/**)"):
        assert rule in settings["permissions"]["deny"]


def test_secret_files_are_ignored_by_git_but_the_example_is_not():
    def ignored(path):
        return subprocess.run(["git", "check-ignore", "-q", path], cwd=REPO_ROOT).returncode == 0

    if not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    assert all(map(ignored, (".env", "backend/.env", ".env.local", "server.pem", "tls.key", "secrets/llm.txt")))
    assert not ignored(".env.example")


def test_commits_and_ci_scan_for_keys():
    hook = (REPO_ROOT / ".githooks" / "pre-commit").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".github" / "workflows" / "edd.yml").read_text(encoding="utf-8")
    assert "gitleaks git --pre-commit" in hook and "--redact" in hook
    assert "gitleaks" in workflow and "--redact" in workflow
    assert "fetch-depth: 0" in workflow, "the scan needs the whole history"


KEY_SETTINGS = ("LLM_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "ZERO_TRUST_JWT_SECRET")


def test_env_example_lists_every_key_setting_without_a_value():
    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    for name in KEY_SETTINGS:
        assert f"#{name}=" in example, f"{name} must be listed, empty and commented out"
    # An empty value would replace the default in config.py.
    assert not [line for line in example if line and not line.startswith("#")]


def test_docker_compose_takes_every_key_from_the_environment():
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for name in KEY_SETTINGS + ("LLM_API_BASE", "LLM_MODEL"):
        assert f"- {name}=${{{name}:-" in compose


@pytest.mark.skipif(shutil.which("gitleaks") is None, reason="gitleaks is not installed")
@pytest.mark.parametrize("value, blocked", [
    ("chk_" + "9f3a17c2" + "e5b80d46" + "71ac2e95", False),  # the id of a chunk in a saved evaluation run
    ("chk_" + "9f3a17c2" + "e5b80d46" + "71ac2e95" + "b1", True),
    ("sk_" + "live_" + "9f3Ka17cQ2e5Rb80dT46" + "71aXc2eW", True),
    ("9f3a17c2" + "e5b80d46" + "71ac2e95", True),
])
def test_the_key_scan_knows_chunk_ids_but_still_finds_keys(value, blocked):
    text = f'"answer": "Password Authentication, `{value}`, source=`https://example.org`"\napi_key = "{value}"\n'
    result = subprocess.run(
        ["gitleaks", "stdin", "--config", str(REPO_ROOT / ".gitleaks.toml"), "--redact", "--no-banner"],
        input=text, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == (1 if blocked else 0), result.stderr
