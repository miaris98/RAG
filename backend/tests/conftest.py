"""Tests must not touch what belongs to this computer.

They sign with a key of their own, and they neither read from nor write to a Milvus that is running here.
"""

import os
import secrets

os.environ["ZERO_TRUST_JWT_SECRET"] = secrets.token_hex(32)
os.environ["MILVUS_PORT"] = "1"
os.environ["ERASURES_DB"] = ":memory:"
