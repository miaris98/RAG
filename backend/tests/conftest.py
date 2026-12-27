"""Tests must not touch what belongs to this computer.

They sign with a key of their own, and they neither read from nor write to a Milvus that is running here.
They do not load the detector for names and addresses either: it is 1.1 GB large and slow on a CPU.
"""

import os
import secrets

os.environ["ZERO_TRUST_JWT_SECRET"] = secrets.token_hex(32)
os.environ["MILVUS_PORT"] = "1"
os.environ["ERASURES_DB"] = ":memory:"
os.environ["ENABLE_GLINER_PII"] = "false"

import pytest  # noqa: E402

from app.security.zero_trust import zero_trust_auth  # noqa: E402


@pytest.fixture(autouse=True)
def the_same_signing_key(monkeypatch):
    """Some measurements use a key of their own. Without this, the tests after them would sign with the wrong one."""
    monkeypatch.setattr(zero_trust_auth, "_secret", None)
