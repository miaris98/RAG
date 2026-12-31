"""P4.4 Zero Trust Short-Lived Service JWT Authority (HS256 + jti replay protection) & Least-Privilege Secrets."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from app import shared_state

MAX_SHORT_LIVED_TTL_SEC = 300.0
# MCP clients keep one token in their configuration and send it with every request.
MCP_AUDIENCE = "rag-mcp"
MAX_TTL_SEC = {MCP_AUDIENCE: 12 * 3600.0}
DEFAULT_SIGNING_KEY = "local-dev-zero-trust-signing-key"
# Everybody can read these in this repository, so everybody could sign a token with them.
PUBLIC_SIGNING_KEYS = {DEFAULT_SIGNING_KEY, "staff-rag-local-zero-trust-secret"}
MIN_KEY_LENGTH = 32
KEY_FILE = Path(__file__).resolve().parents[3] / ".signing" / "local.key"
JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\b")
SECRET_PATTERN_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,})\b"
)


class ZeroTrustError(PermissionError):
    """Raised when a Zero Trust service JWT fails signature, expiry, audience, or replay checks."""


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + pad)


def signing_key() -> str:
    """ZERO_TRUST_JWT_SECRET, or else the key file of this computer, which the first start creates.

    The web UI and the scripts read the same file. Several servers need the variable, because each has its own files.
    """
    if key := os.getenv("ZERO_TRUST_JWT_SECRET"):
        return key
    file = Path(os.getenv("SIGNING_KEY_FILE") or KEY_FILE)
    new = secrets.token_urlsafe(48)
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        with open(file, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as output:
            output.write(new)
        return new
    except FileExistsError:
        try:
            for _ in range(100):  # another program may have created it a moment ago
                if key := file.read_text(encoding="utf-8").strip():
                    return key
                time.sleep(0.02)
        except OSError as error:
            raise ZeroTrustError(f"The key file cannot be read: {error}") from error
        raise ZeroTrustError("The key file is empty. Delete it, and the next start creates a new one.")
    except OSError as error:  # not on stdout: the MCP server talks to its client there
        print(f"[zero trust] no key file ({error}), so only this process can sign its tokens.", file=sys.stderr)
        return new


class ZeroTrustTokenAuthority:
    """Issues and verifies short-lived HS256 service-to-service JWTs with jti replay protection."""

    def __init__(self, signing_secret: Optional[str] = None, issuer: str = "staff-rag-zero-trust"):
        self._secret = signing_secret.encode("utf-8") if signing_secret else None
        self.issuer = issuer
        self._lock = threading.Lock()
        self._seen_jti: Dict[str, float] = {}

    def use_key(self, signing_secret: str) -> None:
        """Replaces the key, so all earlier tokens stop working."""
        self._secret = signing_secret.encode("utf-8")

    def prepare(self) -> None:
        """For the start of the API: creates the key that the web UI waits for, or says why nobody will get in."""
        try:
            self._key()
        except ZeroTrustError as error:
            print(f"[zero trust] every token will be refused. {error}", file=sys.stderr)

    def _key(self) -> bytes:
        """The tokens are the only protection of the API and of the MCP server, so they need a real key."""
        with self._lock:
            if self._secret is None:
                self._secret = signing_key().encode("utf-8")
        if len(self._secret) < MIN_KEY_LENGTH or self._secret.decode("utf-8") in PUBLIC_SIGNING_KEYS:
            raise ZeroTrustError(f"Set ZERO_TRUST_JWT_SECRET to a random text of at least {MIN_KEY_LENGTH} characters.")
        return self._secret

    def key_for(self, purpose: str) -> bytes:
        """Another key for each purpose, so that nothing sealed for one can be used for another."""
        return hmac.new(self._key(), purpose.encode("utf-8"), hashlib.sha256).digest()

    def _prune_jti_unlocked(self, now: float) -> None:
        expired = [jti for jti, exp_ts in self._seen_jti.items() if exp_ts < now]
        for jti in expired:
            self._seen_jti.pop(jti, None)

    def issue_token(
        self,
        subject: str,
        audience: str = "rag-gateway-api",
        roles: Optional[List[str]] = None,
        ttl_sec: float = 120.0,
        tenant_id: str = "default",
    ) -> str:
        longest = MAX_TTL_SEC.get(audience.strip(), MAX_SHORT_LIVED_TTL_SEC)
        if ttl_sec <= 0 or ttl_sec > longest:
            raise ValueError(f"Zero Trust service JWT ttl_sec must be in (0, {longest}].")
        key = self._key()
        now = time.time()
        header = {"alg": "HS256", "typ": "JWT"}
        payload = {
            "iss": self.issuer,
            "sub": subject.strip(),
            "aud": audience.strip(),
            "tenant": tenant_id.strip(),
            "roles": sorted({r.strip().lower() for r in (roles or ["public"]) if r and r.strip()}),
            "iat": round(now, 3),
            "exp": round(now + float(ttl_sec), 3),
            "jti": uuid.uuid4().hex,
        }
        h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        sig = hmac.new(key, signing_input, hashlib.sha256).digest()
        return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"

    def verify_token(
        self,
        token: str,
        expected_audience: str = "rag-gateway-api",
        prevent_replay: bool = True,
    ) -> Dict[str, Any]:
        key = self._key()
        if not token or token.count(".") != 2 or not token.isascii():
            raise ZeroTrustError("Malformed JWT token.")
        h_b64, p_b64, s_b64 = token.split(".")
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        expected_sig = _b64url_encode(hmac.new(key, signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(expected_sig, s_b64):
            raise ZeroTrustError("Invalid JWT cryptographic signature.")

        try:
            claims = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        except Exception as exc:
            raise ZeroTrustError("Invalid JWT payload encoding.") from exc

        now = time.time()
        if claims.get("iss") != self.issuer:
            raise ZeroTrustError("Untrusted JWT issuer.")
        if expected_audience and claims.get("aud") != expected_audience:
            raise ZeroTrustError(f"JWT audience mismatch (expected '{expected_audience}').")
        exp = float(claims.get("exp") or 0.0)
        iat = float(claims.get("iat") or 0.0)
        if now > exp:
            raise ZeroTrustError("Service JWT has expired.")
        longest = MAX_TTL_SEC.get(expected_audience, MAX_SHORT_LIVED_TTL_SEC)
        if (exp - iat) > longest + 1.0:
            raise ZeroTrustError(f"Service JWT TTL exceeds short-lived Zero Trust policy ({longest:.0f}s).")

        jti = str(claims.get("jti") or "")
        if prevent_replay and jti and not self._first_use(jti, exp, now):
            raise ZeroTrustError("Service JWT jti replay detected and rejected.")
        return claims

    def _first_use(self, jti: str, exp: float, now: float) -> bool:
        """With Redis, a token that one process has seen is used up for all. StateDown if nobody can tell."""
        if shared_state.connection:
            seconds = max(1, int(exp - now) + 1)
            return bool(shared_state.connection.ask(lambda redis: redis.set(shared_state.name("used-token", jti), 1, nx=True, ex=seconds)))
        with self._lock:
            self._prune_jti_unlocked(now)
            if jti in self._seen_jti:
                return False
            self._seen_jti[jti] = exp
            return True


class SecretsProvider:
    """Least-privilege secrets loader (env / Vault hook) enforcing per-service allow-lists and log redaction."""

    DEFAULT_ALLOWLIST: Dict[str, Set[str]] = {
        "retrieval_service": {"MILVUS_TOKEN"},
        "observability_service": {"LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"},
        "gateway_service": {"ZERO_TRUST_JWT_SECRET"},
        "sql_opsbot_service": set(),
    }

    def __init__(
        self,
        static_secrets: Optional[Dict[str, str]] = None,
        service_allowlist: Optional[Dict[str, Set[str]]] = None,
    ):
        self._static = dict(static_secrets or {})
        self._allowlist = dict(service_allowlist or self.DEFAULT_ALLOWLIST)

    def register_secret(
        self,
        secret_name: str,
        value: str,
        allowed_services: Optional[Set[str]] = None,
    ) -> None:
        """Registers a managed runtime secret and optional per-service allow-list entries."""
        self._static[secret_name] = value
        for svc in allowed_services or set():
            self._allowlist.setdefault(svc, set()).add(secret_name)

    def get_secret(self, service_name: str, secret_name: str) -> str:
        allowed_keys = self._allowlist.get(service_name, set())
        if secret_name not in allowed_keys:
            raise PermissionError(
                f"Least-privilege violation: service '{service_name}' is not authorized to read '{secret_name}'."
            )
        if secret_name in self._static:
            return self._static[secret_name]
        val = os.getenv(secret_name, "")
        if not val:
            raise KeyError(f"Secret '{secret_name}' not configured.")
        return val

    def redact_secrets(self, text: str) -> str:
        """Scrubs JWTs, known API key formats, and registered secret values before emitting logs/traces."""
        redacted = JWT_RE.sub("[REDACTED_SECRET]", text or "")
        redacted = SECRET_PATTERN_RE.sub("[REDACTED_SECRET]", redacted)
        for val in self._static.values():
            if val and len(val) >= 6:
                redacted = redacted.replace(val, "[REDACTED_SECRET]")
        return redacted


zero_trust_auth = ZeroTrustTokenAuthority()
secrets_provider = SecretsProvider()
