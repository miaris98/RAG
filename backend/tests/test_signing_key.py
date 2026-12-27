"""The key that signs the tokens, and the web UI, which has no login and must therefore stay on this computer."""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

import main
from app.security import access
from app.security.zero_trust import DEFAULT_SIGNING_KEY, ZeroTrustError, ZeroTrustTokenAuthority, zero_trust_auth

ROOT = Path(__file__).resolve().parents[2]


def run_with_key_file(folder, code):
    environment = {**os.environ, "SIGNING_KEY_FILE": str(folder / "sub" / "signing.txt"), "PYTHONPATH": str(ROOT / "backend")}
    environment.pop("ZERO_TRUST_JWT_SECRET")
    result = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_the_first_start_creates_a_private_key_that_all_programs_share(tmp_path):
    token = run_with_key_file(tmp_path, "from app.security.zero_trust import zero_trust_auth as a; print(a.issue_token('x'))")
    check = f"from app.security.zero_trust import zero_trust_auth as a; print(a.verify_token('{token}')['sub'])"
    assert run_with_key_file(tmp_path, check) == "x"
    assert len((tmp_path / "sub" / "signing.txt").read_text()) >= 32
    (tmp_path / "other").mkdir()
    forged = ZeroTrustTokenAuthority("another key that is also long enough to sign with").issue_token("x", roles=["admin"])
    assert TestClient(main.app).get("/audit-logs", headers={"X-Service-Token": forged}).status_code == 401


def test_the_api_creates_the_key_at_its_start(tmp_path):
    """The web UI only reads the file. If the API waited for the first token, there would never be one."""
    run_with_key_file(tmp_path, "from fastapi.testclient import TestClient; import main; TestClient(main.app).__enter__()")
    assert (tmp_path / "sub" / "signing.txt").exists()


@pytest.mark.parametrize("key", [DEFAULT_SIGNING_KEY, "short"])
def test_a_key_that_everybody_knows_signs_nothing(key):
    with pytest.raises(ZeroTrustError):
        ZeroTrustTokenAuthority(key).issue_token("eve", roles=["admin"])


def web_ui():
    spec = importlib.util.spec_from_file_location("web_ui_signing", ROOT / "frontend" / "signing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_web_ui_signs_for_exactly_the_chosen_roles(monkeypatch):
    monkeypatch.setattr(zero_trust_auth, "_secret", None)  # another test may have replaced the key
    token = web_ui().signed(["engineering"], "acme")["X-Service-Token"]
    claims = zero_trust_auth.verify_token(token)
    assert (claims["roles"], claims["tenant"], claims["sub"]) == (["engineering"], "acme", "web-ui")


def test_every_call_of_the_web_ui_is_signed_or_open():
    source = (ROOT / "frontend" / "app.py").read_text(encoding="utf-8")
    open_paths = {route.split()[1] for route in access.OPEN_TO_EVERYBODY}
    calls = re.findall(r"requests\.(?:get|post|delete)\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)", source)
    assert len(calls) == source.count("requests.get(") + source.count("requests.post(") + source.count("requests.delete(")
    for call in calls:
        path = re.search(r"\{BACKEND_URL\}([^\"{]*)", call)[1]
        assert "headers=signed(" in call or path in open_paths, call


def test_only_this_computer_reaches_the_containers_and_the_web_ui():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    for name, service in services.items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} is open to the whole network"
    source = (ROOT / "frontend" / "app.py").read_text(encoding="utf-8")
    assert 'os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")' in source


def test_the_backend_and_the_web_ui_share_the_key_in_docker():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    for name in ("fastapi-backend", "frontend"):
        environment = dict(item.split("=", 1) for item in services[name]["environment"])
        assert "ZERO_TRUST_JWT_SECRET" in environment
        folder = environment["SIGNING_KEY_FILE"].rsplit("/", 1)[0]
        assert any(volume.startswith(f"./.signing:{folder}") for volume in services[name]["volumes"])
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".signing/" in ignored
