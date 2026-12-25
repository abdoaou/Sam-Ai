"""Encrypted local SQLite memory store for multi-session continuity.

- Transcripts are encrypted at rest with Fernet symmetric encryption.
- Stores structured SessionReport JSON per session and loads the last 2 reports
  as context for subsequent sessions.
- Includes explicit delete-data commands (`delete_user_data`, `delete_all_data`, CLI).
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.diagnosis import SessionReport

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "sam_sessions.db"
DEFAULT_KEY_PATH = Path(__file__).resolve().parent.parent / "data" / ".sam_fernet.key"


def _load_or_create_fernet(key_path: Path, explicit_key: bytes | str | None = None) -> Fernet:
    if explicit_key is not None:
        key_bytes = explicit_key.encode("utf-8") if isinstance(explicit_key, str) else explicit_key
        return Fernet(key_bytes)

    env_key = os.environ.get("SAM_FERNET_KEY")
    if env_key:
        return Fernet(env_key.encode("utf-8"))

    key_path.parent.mkdir(parents=True, exist_ok=True)
    if key_path.exists():
        key_bytes = key_path.read_bytes().strip()
    else:
        key_bytes = Fernet.generate_key()
        key_path.write_bytes(key_bytes)
        try:
            os.chmod(key_path, 0o600)
        except OSError:
            pass
    return Fernet(key_bytes)


class SessionMemoryStore:
    """Local-only SQLite store with Fernet-encrypted session transcripts."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        key_path: str | Path = DEFAULT_KEY_PATH,
        fernet_key: bytes | str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.fernet = _load_or_create_fernet(Path(key_path), explicit_key=fernet_key)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_number INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    encrypted_transcript BLOB NOT NULL,
                    encrypted_report BLOB NOT NULL,
                    risk_level TEXT NOT NULL,
                    UNIQUE(user_id, session_number)
                )
                """
            )
            conn.commit()

    def next_session_number(self, user_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(session_number) AS max_s FROM sessions WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            max_s = row["max_s"] if row and row["max_s"] is not None else 0
            return int(max_s) + 1

    def save_session(
        self,
        user_id: str,
        transcript: list[dict[str, str]],
        report: SessionReport,
    ) -> int:
        """Encrypt and persist a session transcript + validated report."""
        created_at = datetime.now(timezone.utc).isoformat()
        enc_transcript = self.fernet.encrypt(json.dumps(transcript, ensure_ascii=False).encode("utf-8"))
        enc_report = self.fernet.encrypt(report.model_dump_json().encode("utf-8"))

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions
                    (user_id, session_number, created_at, encrypted_transcript, encrypted_report, risk_level)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    report.session,
                    created_at,
                    enc_transcript,
                    enc_report,
                    report.risk_level,
                ),
            )
            conn.commit()
        return report.session

    def get_recent_reports(self, user_id: str, limit: int = 2) -> list[SessionReport]:
        """Load the most recent N reports (oldest-to-newest order) for session context."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT encrypted_report FROM sessions
                WHERE user_id = ?
                ORDER BY session_number DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        reports: list[SessionReport] = []
        for row in reversed(rows):
            raw = self.fernet.decrypt(row["encrypted_report"]).decode("utf-8")
            reports.append(SessionReport.model_validate_json(raw))
        return reports

    def get_all_sessions(self, user_id: str) -> list[dict[str, Any]]:
        """Decrypt and return full session history for a user (ordered by session_number)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_number, created_at, encrypted_transcript, encrypted_report, risk_level
                FROM sessions
                WHERE user_id = ?
                ORDER BY session_number ASC
                """,
                (user_id,),
            ).fetchall()
        history: list[dict[str, Any]] = []
        for row in rows:
            transcript = json.loads(self.fernet.decrypt(row["encrypted_transcript"]).decode("utf-8"))
            report = SessionReport.model_validate_json(
                self.fernet.decrypt(row["encrypted_report"]).decode("utf-8")
            )
            history.append(
                {
                    "session_number": int(row["session_number"]),
                    "created_at": row["created_at"],
                    "transcript": transcript,
                    "report": report,
                    "risk_level": row["risk_level"],
                }
            )
        return history

    def list_users(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT user_id FROM sessions ORDER BY user_id").fetchall()
            return [str(r["user_id"]) for r in rows]

    def format_prior_context(self, user_id: str, limit: int = 2) -> str:
        """Build a compact textual summary of the last 2 reports for prompt injection."""
        recent = self.get_recent_reports(user_id, limit=limit)
        if not recent:
            return ""
        chunks: list[str] = ["Previous session provisional summaries (context only):"]
        for rep in recent:
            top = [
                f"{imp.condition}: {imp.criteria_match_pct:.0f}%"
                for imp in rep.provisional_impressions
                if imp.criteria_match_pct > 0
            ][:4]
            scales_str = ", ".join(f"{k}={v.raw} ({v.band})" for k, v in rep.scales.items()) or "none"
            chunks.append(
                f"- Session {rep.session}: top_coverage=[{', '.join(top) or 'none'}]; "
                f"scales=[{scales_str}]; themes={rep.themes[:3]}; "
                f"next_focus={rep.next_session_focus[:2]}"
            )
        return "\n".join(chunks)

    def delete_user_data(self, user_id: str) -> int:
        """Permanently delete all stored sessions for a single user."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            conn.commit()
            return int(cur.rowcount)

    def delete_all_data(self) -> int:
        """Permanently delete all stored sessions across all users."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions")
            conn.commit()
            return int(cur.rowcount)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage Sam's local encrypted session database.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite DB.")
    parser.add_argument("--list-users", action="store_true", help="List user IDs with stored sessions.")
    parser.add_argument("--delete-user", type=str, default=None, help="Delete all data for a user ID.")
    parser.add_argument("--delete-all", action="store_true", help="Delete ALL stored session data.")
    args = parser.parse_args(argv)

    store = SessionMemoryStore(db_path=args.db)
    if args.list_users:
        print("Stored users:", store.list_users())
    if args.delete_user:
        n = store.delete_user_data(args.delete_user)
        print(f"Deleted {n} session(s) for user '{args.delete_user}'.")
    if args.delete_all:
        n = store.delete_all_data()
        print(f"Deleted all {n} session(s) from {args.db}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
