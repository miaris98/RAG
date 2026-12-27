"""Saves the sessions of the tool-calling agent in SQLite, so that a waiting approval survives a restart.

A session holds passages that the agent read. It must therefore disappear when one of these documents is
erased, and after a while in any case.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from typing import Iterable, Optional

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import settings


class AgentSessions:
    def __init__(self, path: Optional[str] = None):
        self._path = path or settings.agent_sessions_db
        self._lock = threading.Lock()
        self._saver: Optional[SqliteSaver] = None

    @property
    def saver(self) -> SqliteSaver:
        """Opens the file on first use, so that importing the app creates no file."""
        with self._lock:
            if self._saver is None:
                connection = sqlite3.connect(self._path, check_same_thread=False)
                connection.execute("PRAGMA secure_delete = ON")  # overwrites deleted text in the file
                # None allows only the safe built-in types. The default would also load any other Python class
                # that somebody writes into the file.
                saver = SqliteSaver(connection, serde=JsonPlusSerializer(allowed_msgpack_modules=None))
                saver.setup()
                with saver.cursor() as cursor:
                    cursor.execute("CREATE TABLE IF NOT EXISTS sessions (thread_id TEXT PRIMARY KEY, used_at REAL)")
                    cursor.execute(
                        "CREATE TABLE IF NOT EXISTS session_documents "
                        "(thread_id TEXT, doc_id TEXT, PRIMARY KEY (thread_id, doc_id))"
                    )
                    # What a crash left behind: text without a session, which nobody could find and delete later.
                    for table in ("checkpoints", "writes", "session_documents"):
                        cursor.execute(f"DELETE FROM {table} WHERE thread_id NOT IN (SELECT thread_id FROM sessions)")
                self._saver = saver
            return self._saver

    def _execute(self, sql: str, *values) -> list:
        with self.saver.cursor() as cursor:
            return cursor.execute(sql, values).fetchall()

    def touch(self, thread_id: str) -> None:
        """Notes that a session is in use, and deletes the ones that nobody used for a while."""
        self._execute("INSERT OR REPLACE INTO sessions VALUES (?, ?)", thread_id, time.time())
        oldest = time.time() - settings.agent_session_days * 86_400
        for (expired,) in self._execute("SELECT thread_id FROM sessions WHERE used_at < ?", oldest):
            self.delete(expired)

    def exists(self, thread_id: str) -> bool:
        return bool(self._execute("SELECT 1 FROM sessions WHERE thread_id = ?", thread_id))

    def remember_documents(self, thread_id: str, doc_ids: Iterable[str]) -> None:
        for doc_id in doc_ids:
            self._execute("INSERT OR IGNORE INTO session_documents VALUES (?, ?)", thread_id, doc_id)

    def delete(self, thread_id: str) -> None:
        self._execute("DELETE FROM sessions WHERE thread_id = ?", thread_id)  # first, so that a crash leaves no session
        self.saver.delete_thread(thread_id)
        self._execute("DELETE FROM session_documents WHERE thread_id = ?", thread_id)
        # The deleted text is also in the file with the newest changes, until SQLite empties it.
        self._execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def forget_document(self, doc_id: str) -> int:
        """Deletes every session that read this document."""
        if self._saver is None and not os.path.exists(self._path):
            return 0  # nobody has used the agent yet
        threads = [row[0] for row in self._execute("SELECT thread_id FROM session_documents WHERE doc_id = ?", doc_id)]
        for thread_id in threads:
            self.delete(thread_id)
        return len(threads)

    def close(self) -> None:
        with self._lock:
            if self._saver is not None:
                self._saver.conn.close()
                self._saver = None


agent_sessions = AgentSessions()
