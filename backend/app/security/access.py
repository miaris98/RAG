"""Who may do what in the HTTP API. Only the signed token gives rights, never a field or a header of the request.

    anonymous   no token: reads public documents of the default tenant
    reader      reads the documents of its roles, in its own tenant
    writer      also adds and erases documents of its own tenant (AGENT_WRITE_ROLES)
    auditor     compliance or admin of the default tenant: also reads the logs and questions of everybody
    operator    admin of the default tenant: also runs the platform
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterable, List, Optional, Set, TypeVar

from fastapi import Depends, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from app.agent.operations import Caller
from app.agent.sessions import person_key
from app.config import settings
from app.security.zero_trust import ZeroTrustError, zero_trust_auth
from app.shared_state import off_the_loop

HOME_TENANT = "default"
AUDIT_ROLES = {"compliance", "admin"}

# Every other endpoint asks for one of the checks below. A test compares this list with the real endpoints.
OPEN_TO_EVERYBODY = {
    "GET /health",
    "GET /health/resilience",
    "GET /metrics",
    "GET /metrics/prometheus",
    "GET /.well-known/agent.json",
    "GET /agent/subagents",
    "GET /cache/stats",
    "GET /data/boundaries",
    "GET /discovery/services",
    "GET /inventory/sql-status",  # the same service tables that the agent reads for everybody
    "POST /inventory/sql-query",
    "GET /ops/chaos",
    "GET /ops/feature-flags",
    "POST /security/verify",
}
Model = TypeVar("Model", bound=BaseModel)
token_header = APIKeyHeader(name="X-Service-Token", auto_error=False, description="A token works for one request.")


async def caller(token: Optional[str] = Depends(token_header)) -> Caller:
    """Name, tenant and roles from the signed token."""
    token = (token or "").strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    if not token:
        return Caller()
    try:
        claims = await off_the_loop(zero_trust_auth.verify_token, token)
    except ZeroTrustError as error:
        raise HTTPException(status_code=401, detail=str(error)) from error
    return Caller(claims["sub"], claims.get("tenant") or HOME_TENANT, tuple(sorted({"public", *claims["roles"]})))


def _check(who: Caller, roles: Iterable[str], home_only: bool) -> Caller:
    if who == Caller():
        raise HTTPException(status_code=401, detail="This needs a signed token in the header X-Service-Token.")
    if not set(who.roles) & set(roles) or (home_only and who.tenant_id != HOME_TENANT):
        raise HTTPException(status_code=403, detail="Your token does not allow this.")
    return who


async def signed_in(who: Caller = Depends(caller)) -> Caller:
    return _check(who, who.roles, home_only=False)


async def writer(who: Caller = Depends(caller)) -> Caller:
    return _check(who, settings.agent_write_roles, home_only=False)


async def auditor(who: Caller = Depends(caller)) -> Caller:
    return _check(who, AUDIT_ROLES, home_only=True)


async def operator(who: Caller = Depends(caller)) -> Caller:
    return _check(who, {"admin"}, home_only=True)


def is_auditor(who: Caller) -> bool:
    return who.tenant_id == HOME_TENANT and bool(set(who.roles) & AUDIT_ROLES)


def may_see(document: Dict[str, Any], who: Caller) -> bool:
    """If the title of a document may appear in a list."""
    own = document["tenant_id"] == who.tenant_id
    return is_auditor(who) or (own and (who.may_write or bool(set(document["access_roles"]) & set(who.roles))))


def may_erase(document: Dict[str, Any], who: Caller) -> bool:
    own = document["tenant_id"] == who.tenant_id
    return ("admin" in who.roles and (own or who.tenant_id == HOME_TENANT)) or (
        own and who.may_write and bool(set(document["access_roles"]) & set(who.roles))
    )


def own_tenant(asked: str, who: Caller) -> str:
    if asked != who.tenant_id:
        raise HTTPException(status_code=403, detail=f"Your token does not belong to the tenant '{asked}'.")
    return asked


def _clean(roles: Iterable[str]) -> Set[str]:
    return {role.strip().lower() for role in roles if role and role.strip()}


def allowed_roles(asked: Iterable[str], who: Caller) -> List[str]:
    roles = _clean(asked)
    if beyond := roles - set(who.roles):
        raise HTTPException(status_code=403, detail=f"Your token does not hold: {', '.join(sorted(beyond))}.")
    return sorted(roles)


def within_rights(request: Model, who: Caller) -> Model:
    """Puts the rights of the caller into the request. It may ask for fewer roles, but never for more.

    A request for more is an error. If it were cut down silently, the caller could believe that it had worked.
    """
    changes: Dict[str, Any] = {"tenant_id": who.tenant_id}
    if "tenant_id" in request.model_fields_set:
        own_tenant(request.tenant_id, who)  # type: ignore[attr-defined]
    if "user_roles" in type(request).model_fields:
        asked = request.user_roles if "user_roles" in request.model_fields_set else who.roles  # type: ignore[attr-defined]
        changes["user_roles"] = allowed_roles(asked, who)
    if getattr(request, "session_id", None):  # the same id from two callers must not share one memory
        name = hashlib.sha256(request.session_id.encode("utf-8")).hexdigest()  # type: ignore[attr-defined]
        changes["session_id"] = f"{person_key(who.tenant_id, who.subject)}-{name}"
    return request.model_copy(update=changes)
