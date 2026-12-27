"""Signs the requests of the web UI. The API gives rights only to a signed token.

The web UI has no login: whoever opens it can choose any role. That is fine for a demo on one computer, and the
reason why it listens on this computer only. The image of the web UI does not hold the code of the backend, so the
few lines for the token are repeated here. test_access_rights.py checks that the backend accepts them.
"""

import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable

KEY_FILE = Path(__file__).resolve().parents[1] / ".signing" / "local.key"


def _key() -> bytes:
    """The backend creates the file at its first start."""
    key = os.getenv("ZERO_TRUST_JWT_SECRET")
    return (key or Path(os.getenv("SIGNING_KEY_FILE") or KEY_FILE).read_text(encoding="utf-8").strip()).encode("utf-8")


def _encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def signed(roles: Iterable[str], tenant: str = "default") -> Dict[str, str]:
    """The header for one request. A token works only once."""
    now = time.time()
    claims = {
        "iss": "staff-rag-zero-trust",
        "sub": "web-ui",
        "aud": "rag-gateway-api",
        "tenant": tenant or "default",
        "roles": sorted(roles),
        "iat": now,
        "exp": now + 60,
        "jti": uuid.uuid4().hex,
    }
    parts = [_encode(json.dumps(part).encode("utf-8")) for part in ({"alg": "HS256", "typ": "JWT"}, claims)]
    try:
        key = _key()
    except OSError:
        return {}  # without a key the request is anonymous, and the API says what is missing
    signature = hmac.new(key, ".".join(parts).encode("ascii"), hashlib.sha256).digest()
    return {"X-Service-Token": ".".join([*parts, _encode(signature)])}


def signer(*roles: str, tenant: str = "default") -> Callable[[Any], Any]:
    """For `auth=` of the library requests. It signs every request that has no token yet."""

    def sign(request: Any) -> Any:
        if "X-Service-Token" not in request.headers:
            request.headers.update(signed(roles, tenant))
        return request

    return sign
