"""Signed calls to the API for tests. A token works only once, so every request gets a new one."""

from fastapi.testclient import TestClient

from app.security.zero_trust import zero_trust_auth

EVERYTHING = ("public", "engineering", "compliance", "admin")


class SignedAs:
    def __init__(self, *roles, subject="tester", tenant="default"):
        self.roles, self.subject, self.tenant = list(roles), subject, tenant

    def __call__(self, request):
        if "X-Service-Token" not in request.headers:
            request.headers["X-Service-Token"] = zero_trust_auth.issue_token(
                self.subject, roles=self.roles, tenant_id=self.tenant
            )
        return request


def signed_client(app, *roles, **identity):
    """Without roles, the caller holds all of them."""
    client = TestClient(app)
    client.auth = SignedAs(*(roles or EVERYTHING), **identity)
    return client
