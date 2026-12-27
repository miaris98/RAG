"""Tests sign with a key of their own. Otherwise they would create the key file of this computer, or use it."""

import os
import secrets

os.environ["ZERO_TRUST_JWT_SECRET"] = secrets.token_hex(32)
