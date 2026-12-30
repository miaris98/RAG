"""Copies all documents from an old Milvus into a new, empty one. Milvus 3 cannot open the files of 2.3.

  docker compose stop fastapi-backend
  docker compose -f docker-compose.old-milvus.yml up -d
  docker compose up -d milvus
  python scripts/move_milvus.py
  docker compose -f docker-compose.old-milvus.yml down
  docker compose up -d

Do this before the app starts with the new Milvus. The app notes erasures that Milvus missed, and does them at its next
start. If that start comes first, it finds an empty Milvus and crosses the notes out, and the move would bring the erased
documents back.

The old volumes stay. They still hold every document, also those that are erased later, so delete them once the new
Milvus works. If the app was moving to another embedding model, only the model in use is copied.
"""

import argparse
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.retrieval.milvus_copy import TIMEOUT_S, MilvusCopy  # noqa: E402


class Server(MilvusCopy):
    """Its notes are only in the memory, because the ones on the disk belong to the app."""

    def __init__(self, address: str, model: str = ""):
        super().__init__(":memory:", model)
        self.address = address

    def _reachable(self) -> bool:
        host, port = self.address.rsplit(":", 1)
        try:
            with socket.create_connection((host, int(port)), timeout=2):
                return True
        except OSError:
            return False

    def _client(self):
        from pymilvus import MilvusClient

        return MilvusClient(uri=f"http://{self.address}", timeout=TIMEOUT_S)

    def count(self) -> int:
        def ask(client) -> int:
            wanted = {"filter": "", "output_fields": ["count(*)"], "consistency_level": "Strong"}
            return sum(client.query(name, timeout=TIMEOUT_S, **wanted)[0]["count(*)"] for name in self._collections(client))

        number = self._use(ask)
        if number is None:
            raise SystemExit(f"The Milvus at {self.address} does not answer.")
        return number


def move(old_address: str, new_address: str) -> int:
    old = Server(old_address)
    if Server(new_address).count():
        raise SystemExit(f"The Milvus at {new_address} already holds documents, so nothing was copied.")
    old.count()
    model = old.model_in_use()
    passages = old.catch_up()
    new = Server(new_address, model)
    new._loaded = True  # it is empty, so there is nothing to load
    new.save(passages)
    arrived = new.count()
    if arrived != len(passages) or (model and not new.use_this()):
        raise SystemExit(f"Only {arrived:,} of {len(passages):,} passages arrived. Clear the new Milvus and try again.")
    return arrived


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", default="127.0.0.1:19531")
    parser.add_argument("--new", default="127.0.0.1:19530")
    args = parser.parse_args()
    print(f"{move(args.old, args.new):,} passages copied. The old volumes still hold all of them, so delete them when the app works.")


if __name__ == "__main__":
    main()
