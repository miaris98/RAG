"""Saves the sessions of the tool-calling agent in SQLite, so that a waiting approval survives a restart.

A session holds passages that the agent read. It must therefore disappear when one of these documents is
erased, and after a while in any case.

The file also notes what must survive a crash: approved changes that have begun, and erasures that have begun. Both
notes hold ids and no text.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from typing import Iterable, NamedTuple, Optional

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import settings


def person_key(tenant_id: str, subject: str) -> str:
    """Stands for a person in the file, so that it holds no names."""
    return hashlib.sha256(json.dumps([tenant_id, subject]).encode("utf-8")).hexdigest()


class Change(NamedTuple):
    """An approved change that has begun."""

    tool: str
    doc_id: str
    done: bool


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
                    cursor.execute(
                        "CREATE TABLE IF NOT EXISTS changes (call_id TEXT PRIMARY KEY, thread_id TEXT, tool TEXT, "
                        "doc_id TEXT, done INTEGER, noted_at REAL)"
                    )
                    cursor.execute("CREATE TABLE IF NOT EXISTS erasures (doc_id TEXT PRIMARY KEY)")
                    cursor.execute("CREATE TABLE IF NOT EXISTS session_people (thread_id TEXT PRIMARY KEY, person TEXT)")
                    cursor.execute(
                        "CREATE TABLE IF NOT EXISTS user_facts (person TEXT, kind TEXT, value TEXT, source TEXT, "
                        "said_at REAL, expires_at REAL, PRIMARY KEY (person, kind))"
                    )
                    # An erasure that a crash interrupted. Its document is gone, so nobody can ask for it again.
                    cursor.execute(
                        "DELETE FROM sessions WHERE thread_id IN "
                        "(SELECT thread_id FROM session_documents JOIN erasures USING (doc_id))"
                    )
                    cursor.execute("DELETE FROM erasures")
                    # What a crash left behind: text without a session, which nobody could find and delete later.
                    for table in ("checkpoints", "writes", "session_documents", "session_people"):
                        cursor.execute(f"DELETE FROM {table} WHERE thread_id NOT IN (SELECT thread_id FROM sessions)")
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # see `delete`
                self._saver = saver
            return self._saver

    def execute(self, sql: str, *values) -> list:
        with self.saver.cursor() as cursor:
            return cursor.execute(sql, values).fetchall()

    def touch(self, thread_id: str, person: str) -> None:
        """Notes that a session is in use. Call `delete_expired` first, or an expired one comes back to life."""
        self.execute("INSERT OR REPLACE INTO session_people VALUES (?, ?)", thread_id, person)
        self.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?)", thread_id, time.time())

    def used_at(self, thread_id: str) -> float:
        rows = self.execute("SELECT used_at FROM sessions WHERE thread_id = ?", thread_id)
        return rows[0][0] if rows else 0.0

    def used_again(self, thread_id: str) -> None:
        """Unlike `touch`, this never brings back a session that was erased a moment ago."""
        self.execute("UPDATE sessions SET used_at = ? WHERE thread_id = ?", time.time(), thread_id)

    def delete_expired(self) -> None:
        """Deletes the sessions that nobody used for a while."""
        if self._unused:
            return
        oldest = time.time() - settings.agent_session_days * 86_400
        for (expired,) in self.execute("SELECT thread_id FROM sessions WHERE used_at < ?", oldest):
            self.delete(expired)
        self.execute("DELETE FROM changes WHERE noted_at < ?", oldest)

    def note_change(self, call_id: str, thread_id: str, tool: str, doc_id: str) -> None:
        """Call this right before an approved change. If the document is erased later, the session is deleted as well."""
        self.remember_documents(thread_id, [doc_id])
        self.execute("INSERT OR REPLACE INTO changes VALUES (?, ?, ?, ?, 0, ?)", call_id, thread_id, tool, doc_id, time.time())

    def change_is_done(self, call_id: str) -> None:
        self.execute("UPDATE changes SET done = 1 WHERE call_id = ?", call_id)

    def begun_change(self, call_id: str, thread_id: str) -> Optional[Change]:
        rows = self.execute("SELECT tool, doc_id, done FROM changes WHERE call_id = ? AND thread_id = ?", call_id, thread_id)
        return Change(rows[0][0], rows[0][1], bool(rows[0][2])) if rows else None

    def exists(self, thread_id: str) -> bool:
        return bool(self.execute("SELECT 1 FROM sessions WHERE thread_id = ?", thread_id))

    def remember_documents(self, thread_id: str, doc_ids: Iterable[str]) -> None:
        for doc_id in doc_ids:
            self.execute("INSERT OR IGNORE INTO session_documents VALUES (?, ?)", thread_id, doc_id)

    def delete(self, thread_id: str) -> None:
        self.execute("DELETE FROM sessions WHERE thread_id = ?", thread_id)  # first, so that a crash leaves no session
        self.saver.delete_thread(thread_id)
        self.execute("DELETE FROM session_documents WHERE thread_id = ?", thread_id)
        self.execute("DELETE FROM session_people WHERE thread_id = ?", thread_id)
        self.empty_the_log()

    def empty_the_log(self) -> None:
        """Deleted text is also in the file with the newest changes, until SQLite empties it."""
        self.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def forget_person(self, person: str) -> int:
        """Deletes every session of this person."""
        threads = [row[0] for row in self.execute("SELECT thread_id FROM session_people WHERE person = ?", person)]
        for thread_id in threads:
            self.delete(thread_id)
        return len(threads)

    @property
    def _unused(self) -> bool:
        return self._saver is None and not os.path.exists(self._path)

    def note_erasure(self, doc_id: str) -> None:
        """Call this before anything is erased. If the program stops before `forget_document`, the next start does it."""
        if not self._unused:
            self.execute("INSERT OR IGNORE INTO erasures VALUES (?)", doc_id)

    def forget_document(self, doc_id: str) -> int:
        """Deletes every session that read this document."""
        if self._unused:
            return 0  # nobody has used the agent yet
        threads = [row[0] for row in self.execute("SELECT thread_id FROM session_documents WHERE doc_id = ?", doc_id)]
        for thread_id in threads:
            self.delete(thread_id)
        self.execute("DELETE FROM erasures WHERE doc_id = ?", doc_id)
        return len(threads)

    def close(self) -> None:
        with self._lock:
            if self._saver is not None:
                self._saver.conn.close()
                self._saver = None


agent_sessions = AgentSessions()
