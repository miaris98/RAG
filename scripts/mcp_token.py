"""Signs a token for an MCP client. It needs the signing key of the API, from the environment or from .env.

    python scripts/mcp_token.py --subject rita --roles public,engineering --hours 8
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.security.zero_trust import MCP_AUDIENCE, ZeroTrustError, zero_trust_auth  # noqa: E402


def main(arguments: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subject", required=True, help="the name that the audit log shows")
    parser.add_argument("--roles", default="public", help="separated by commas")
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--hours", type=float, default=8, help="at most 12")
    options = parser.parse_args(arguments)
    try:
        token = zero_trust_auth.issue_token(
            options.subject, MCP_AUDIENCE, options.roles.split(","), options.hours * 3600, options.tenant
        )
    except (ValueError, ZeroTrustError) as error:
        print(error, file=sys.stderr)
        return 1
    print(token)
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    zero_trust_auth.use_key(os.getenv("ZERO_TRUST_JWT_SECRET", ""))
    sys.exit(main())
