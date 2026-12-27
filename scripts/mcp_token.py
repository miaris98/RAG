"""Signs a token for an MCP client, or for one request to the HTTP API. It needs the signing key of the API.

    python scripts/mcp_token.py --subject rita --roles public,engineering --hours 8
    python scripts/mcp_token.py --subject rita --roles compliance --for api
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.security.zero_trust import MAX_SHORT_LIVED_TTL_SEC, MCP_AUDIENCE, ZeroTrustError, zero_trust_auth  # noqa: E402


def main(arguments: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subject", required=True, help="the name that the audit log shows")
    parser.add_argument("--roles", default="public", help="separated by commas")
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--hours", type=float, default=8, help="at most 12")
    parser.add_argument("--for", dest="use", choices=("mcp", "api"), default="mcp", help="api: one request, within 5 minutes")
    options = parser.parse_args(arguments)
    audience, seconds = MCP_AUDIENCE, options.hours * 3600
    if options.use == "api":
        audience, seconds = "rag-gateway-api", MAX_SHORT_LIVED_TTL_SEC
    try:
        token = zero_trust_auth.issue_token(
            options.subject, audience, options.roles.split(","), seconds, options.tenant
        )
    except (ValueError, ZeroTrustError) as error:
        print(error, file=sys.stderr)
        return 1
    print(token)
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    sys.exit(main())
