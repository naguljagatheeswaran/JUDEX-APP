"""Local, review-first storage for Judex feedback."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _is_postgres_target(target: str | Path) -> bool:
    return str(target).strip().lower().startswith(("postgres://", "postgresql://"))


class _ConnectionWrapper:
    """Uniform SQLite / PostgreSQL connection wrapper for repository queries."""

    def __init__(self, target: str | Path) -> None:
        self.is_postgres = _is_postgres_target(target)
        if self.is_postgres:
            import psycopg2
            import psycopg2.extras

            self._conn = psycopg2.connect(str(target), connect_timeout=10)
            self._cursor_factory = psycopg2.extras.RealDictCursor
        else:
            path = Path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(path, timeout=10.0)
            self._conn.row_factory = sqlite3.Row
            self._cursor_factory = None

    def __enter__(self) -> _ConnectionWrapper:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is None:
            self._conn.commit()
        else:
            self._conn.rollback()
        if self.is_postgres:
            self._conn.close()

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> Any:
        if self.is_postgres:
            cur = self._conn.cursor(cursor_factory=self._cursor_factory)
            cur.execute(query.replace("?", "%s"), params)
            return cur
        return self._conn.execute(query, params)

    def executescript(self, script: str) -> None:
        if self.is_postgres:
            cur = self._conn.cursor(cursor_factory=self._cursor_factory)
            for stmt in script.split(";"):
                if stmt.strip():
                    cur.execute(stmt)
        else:
            self._conn.executescript(script)


#: The single account with the highest authority in every Judex deployment.
SUPERADMIN_USERNAME = "admin0"

#: Named leadership accounts. ``role`` is the highest role each account may
#: hold, so the hierarchy cannot be altered through the admin panel itself.
ADMIN_DIRECTORY: dict[str, dict[str, str]] = {
    "admin0": {"display_name": "J Nagul", "role": "superadmin"},
    "admin1": {"display_name": "Navneet Padmaraj", "role": "admin"},
    "admin2": {"display_name": "Akash Jain", "role": "admin"},
    "admin3": {"display_name": "Kabir Gupta", "role": "admin"},
}
NAMED_ADMINS = ADMIN_DIRECTORY

ROLE_RANK = {"reviewer": 1, "admin": 2, "superadmin": 3}


def _normalise_username(username: str) -> str:
    return (username or "").strip().lower()


def admin_profile(username: str) -> dict[str, str] | None:
    """Return the configured leadership profile for ``username``, if any."""
    profile = ADMIN_DIRECTORY.get(_normalise_username(username))
    return dict(profile) if profile else None


def admin_display_name(username: str) -> str:
    """Return a human-readable name for an account, falling back to its id."""
    profile = admin_profile(username)
    return profile["display_name"] if profile else _normalise_username(username)


def is_superadmin(username: str, role: str | None = None) -> bool:
    """True only for the canonical highest-authority account."""
    if role is not None and role != "superadmin":
        return False
    return _normalise_username(username) == SUPERADMIN_USERNAME


def role_at_least(role: str | None, required: str) -> bool:
    """Compare authority levels using the reviewer/admin/superadmin ladder."""
    return ROLE_RANK.get(role or "", 0) >= ROLE_RANK.get(required, 99)


class FeedbackRepository:
    """Persist user feedback locally and expose approved records for training."""

    _VALID_STATUSES = frozenset({"pending", "approved", "rejected"})

    def __init__(self, database_path: str | Path) -> None:
        self.database_target = database_path
        self._is_postgres = _is_postgres_target(database_path)
        if not self._is_postgres:
            self.database_path = Path(database_path)
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> _ConnectionWrapper:
        return _ConnectionWrapper(self.database_target)

    def _initialise(self) -> None:
        pk = "SERIAL PRIMARY KEY" if self._is_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
        with self._connect() as connection:
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS feedback (
                    id {pk},
                    input_text TEXT NOT NULL,
                    suggested_section INTEGER,
                    selected_section INTEGER NOT NULL,
                    suggested_classifier TEXT,
                    selected_classifier TEXT,
                    classifier_verdict TEXT CHECK (classifier_verdict IN ('correct', 'incorrect')),
                    verdict TEXT NOT NULL CHECK (verdict IN ('correct', 'incorrect')),
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'approved', 'rejected')),
                    created_at TEXT NOT NULL
                )
                """
            )
            if not self._is_postgres:
                # Keep existing local capstone databases compatible after the
                # feedback flow was extended from BNS-only to two-stage learning.
                existing = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(feedback)").fetchall()
                }
                for column in (
                    "suggested_classifier TEXT",
                    "selected_classifier TEXT",
                    "classifier_verdict TEXT",
                ):
                    name = column.split()[0]
                    if name not in existing:
                        connection.execute(f"ALTER TABLE feedback ADD COLUMN {column}")

    def submit(
        self,
        input_text: str,
        suggested_section: int | None,
        selected_section: int,
        verdict: str,
        suggested_classifier: str,
        selected_classifier: str,
        classifier_verdict: str,
    ) -> None:
        if verdict not in {"correct", "incorrect"}:
            raise ValueError("verdict must be 'correct' or 'incorrect'")
        if classifier_verdict not in {"correct", "incorrect"}:
            raise ValueError("classifier_verdict must be 'correct' or 'incorrect'")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO feedback
                    (input_text, suggested_section, selected_section, suggested_classifier,
                     selected_classifier, classifier_verdict, verdict, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    input_text.strip(), suggested_section, selected_section,
                    suggested_classifier, selected_classifier, classifier_verdict, verdict, now,
                ),
            )

    def pending(self) -> list[sqlite3.Row]:
        return self.list_by_status("pending", limit=None)

    def list_by_status(self, status: str, limit: int | None = 100) -> list[sqlite3.Row]:
        """Return feedback records filtered by review status, newest first."""
        if status not in self._VALID_STATUSES:
            raise ValueError("status must be 'pending', 'approved', or 'rejected'")
        query = "SELECT * FROM feedback WHERE status = ? ORDER BY id DESC"
        params: tuple[object, ...] = (status,)
        if limit is not None:
            query += " LIMIT ?"
            params = (status, max(1, int(limit)))
        with self._connect() as connection:
            return connection.execute(query, params).fetchall()

    def set_status(self, feedback_id: int, status: str) -> None:
        if status not in self._VALID_STATUSES:
            raise ValueError("status must be 'pending', 'approved', or 'rejected'")
        with self._connect() as connection:
            connection.execute(
                "UPDATE feedback SET status = ? WHERE id = ?", (status, feedback_id)
            )

    def update_and_approve(
        self,
        feedback_id: int,
        selected_section: int,
        selected_classifier: str | None = None,
    ) -> None:
        """Update the target section/classifier and approve the feedback record."""
        with self._connect() as connection:
            if selected_classifier is not None:
                connection.execute(
                    "UPDATE feedback SET selected_section = ?, selected_classifier = ?, status = 'approved' WHERE id = ?",
                    (selected_section, selected_classifier, feedback_id),
                )
            else:
                connection.execute(
                    "UPDATE feedback SET selected_section = ?, status = 'approved' WHERE id = ?",
                    (selected_section, feedback_id),
                )

    def bulk_set_status(self, feedback_ids: list[int], status: str) -> int:
        """Update status for multiple feedback records at once."""
        if status not in self._VALID_STATUSES:
            raise ValueError("status must be 'pending', 'approved', or 'rejected'")
        if not feedback_ids:
            return 0
        placeholders = ",".join("?" for _ in feedback_ids)
        with self._connect() as connection:
            cursor = connection.execute(
                f"UPDATE feedback SET status = ? WHERE id IN ({placeholders})",
                (status, *feedback_ids),
            )
            return int(cursor.rowcount)

    def delete_by_status(self, status: str) -> int:
        """Permanently delete feedback records with the given status."""
        if status not in self._VALID_STATUSES:
            raise ValueError("status must be 'pending', 'approved', or 'rejected'")
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM feedback WHERE status = ?", (status,)
            )
            return int(cursor.rowcount)

    def all_records(self, limit: int = 500) -> list[sqlite3.Row]:
        """Return all feedback records newest first for analytics and export."""
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (max(1, int(limit)),)
            ).fetchall()

    def search(
        self, query: str, status: str | None = None, limit: int = 100
    ) -> list[sqlite3.Row]:
        """Find feedback by narrative text or classifier label, newest first."""
        term = (query or "").strip()
        clauses: list[str] = []
        params: list[object] = []
        if term:
            # Escape LIKE wildcards so a literal '%' or '_' stays literal.
            escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like = f"%{escaped}%"
            clauses.append(
                "(input_text LIKE ? ESCAPE '\\' OR COALESCE(suggested_classifier, '') LIKE ? ESCAPE '\\' "
                "OR COALESCE(selected_classifier, '') LIKE ? ESCAPE '\\')"
            )
            params.extend((like, like, like))
        if status is not None:
            if status not in self._VALID_STATUSES:
                raise ValueError("status must be 'pending', 'approved', or 'rejected'")
            clauses.append("status = ?")
            params.append(status)
        query_sql = "SELECT * FROM feedback"
        if clauses:
            query_sql += " WHERE " + " AND ".join(clauses)
        query_sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._connect() as connection:
            return connection.execute(query_sql, params).fetchall()

    def status_summary(self) -> dict[str, int]:
        """Return counts for every review status (missing statuses count as 0)."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT status, COUNT(*) AS count FROM feedback GROUP BY status"
            ).fetchall()
        summary = {status: 0 for status in sorted(self._VALID_STATUSES)}
        for row in rows:
            summary[str(row["status"])] = int(row["count"])
        return summary

    def verdict_breakdown(self) -> list[tuple[str, int]]:
        """Return how often users marked the BNS suggestion correct/incorrect."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT verdict, COUNT(*) AS count FROM feedback GROUP BY verdict ORDER BY count DESC"
            ).fetchall()
        return [(str(row["verdict"]), int(row["count"])) for row in rows]

    def activity_by_day(self, days: int = 14) -> list[tuple[str, int]]:
        """Return a continuous daily feedback series for dashboard charts."""
        span = max(1, int(days))
        today = datetime.now(timezone.utc).date()
        start = today - timedelta(days=span - 1)
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS count
                   FROM feedback WHERE created_at >= ? GROUP BY day ORDER BY day""",
                (start.isoformat(),),
            ).fetchall()
        counts = {str(row["day"]): int(row["count"]) for row in rows}
        return [
            ((start + timedelta(days=offset)).isoformat(), counts.get((start + timedelta(days=offset)).isoformat(), 0))
            for offset in range(span)
        ]

    def breakdown(
        self, column: str, status: str | None = "approved", limit: int = 8
    ) -> list[tuple[str, int]]:
        """Top values for a feedback column, used by the insights dashboard."""
        if column not in {"selected_section", "selected_classifier", "verdict"}:
            raise ValueError("unsupported breakdown column")
        sql = f"SELECT {column} AS label, COUNT(*) AS count FROM feedback"
        params: list[object] = []
        if status is not None:
            if status not in self._VALID_STATUSES:
                raise ValueError("status must be 'pending', 'approved', or 'rejected'")
            sql += " WHERE status = ?"
            params.append(status)
        sql += " GROUP BY label ORDER BY count DESC, label ASC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._connect() as connection:
            rows = connection.execute(sql, params).fetchall()
        return [(str(row["label"]), int(row["count"])) for row in rows]

    def delete_by_ids(self, feedback_ids: list[int]) -> int:
        """Permanently delete selected feedback records (highest authority only)."""
        ids = [int(value) for value in feedback_ids]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as connection:
            cursor = connection.execute(
                f"DELETE FROM feedback WHERE id IN ({placeholders})", ids
            )
            return int(cursor.rowcount)

    def add_approved_example(
        self,
        input_text: str,
        selected_section: int,
        selected_classifier: str,
    ) -> None:
        """Store a curated training example directly as an approved record.

        Both the section and classifier training readers pick up this row, so
        the live engine rebuilds on the next request without a redeploy.
        """
        text = (input_text or "").strip()
        if len(text) < 12:
            raise ValueError("Complaint text must be at least 12 characters")
        try:
            section = int(selected_section)
        except (TypeError, ValueError) as exc:
            raise ValueError("BNS section must be a number") from exc
        if section <= 0:
            raise ValueError("BNS section must be a positive number")
        classifier = (selected_classifier or "").strip()
        if not classifier:
            raise ValueError("Complaint category is required")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO feedback
                    (input_text, suggested_section, selected_section, suggested_classifier,
                     selected_classifier, classifier_verdict, verdict, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'correct', 'correct', 'approved', ?)
                """,
                (text, section, section, classifier, classifier, now),
            )

    def approved_training_examples(self) -> list[tuple[str, int]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT input_text, selected_section
                FROM feedback
                WHERE status = 'approved'
                ORDER BY id
                """
            ).fetchall()
        return [(row["input_text"], row["selected_section"]) for row in rows]

    def approved_classifier_examples(self) -> list[tuple[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT input_text, selected_classifier
                FROM feedback
                WHERE status = 'approved' AND selected_classifier IS NOT NULL
                ORDER BY id
                """
            ).fetchall()
        return [(row["input_text"], row["selected_classifier"]) for row in rows]

    def count_by_status(self, status: str) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM feedback WHERE status = ?", (status,)
            ).fetchone()
        return int(row["count"])


class AdminAuthRepository:
    """Local admin authentication with PBKDF2 password hashes and audit logs."""

    SESSION_MINUTES = 30
    MAX_FAILED_ATTEMPTS = 5
    LOCKOUT_MINUTES = 15
    MIN_PASSWORD_LENGTH = 1
    _PBKDF2_ITERATIONS = 600_000
    _VALID_ROLES = frozenset({"superadmin", "admin", "reviewer"})
    _USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,31}$")

    def __init__(self, database_path: str | Path) -> None:
        self.database_target = database_path
        self._is_postgres = _is_postgres_target(database_path)
        if not self._is_postgres:
            self.database_path = Path(database_path)
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> _ConnectionWrapper:
        return _ConnectionWrapper(self.database_target)

    def _initialise(self) -> None:
        pk = "SERIAL PRIMARY KEY" if self._is_postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
        with self._connect() as connection:
            connection.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS admin_users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('superadmin', 'admin', 'reviewer')),
                    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
                    display_name TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS admin_login_attempts (
                    id {pk},
                    username TEXT NOT NULL,
                    success INTEGER NOT NULL CHECK (success IN (0, 1)),
                    attempted_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS admin_audit_log (
                    id {pk},
                    username TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS admin_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS admin_notes (
                    id {pk},
                    author TEXT NOT NULL,
                    content TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS admin_note_reactions (
                    id {pk},
                    note_id INTEGER NOT NULL,
                    username TEXT NOT NULL,
                    emoji TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS admin_chat_messages (
                    id {pk},
                    sender TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS admin_game_scores (
                    username TEXT PRIMARY KEY,
                    played INTEGER NOT NULL DEFAULT 0,
                    correct INTEGER NOT NULL DEFAULT 0,
                    streak INTEGER NOT NULL DEFAULT 0,
                    best_streak INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS admin_custom_rules (
                    id {pk},
                    section_number INTEGER NOT NULL,
                    phrase TEXT NOT NULL,
                    weight REAL NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            connection.execute(
                """CREATE UNIQUE INDEX IF NOT EXISTS idx_admin_note_reaction_unique
                   ON admin_note_reactions (note_id, username, emoji)"""
            )
            connection.execute(
                """CREATE UNIQUE INDEX IF NOT EXISTS idx_admin_custom_rule_unique
                   ON admin_custom_rules (section_number, phrase)"""
            )
            if self._is_postgres:
                # Existing deployments may predate the evidence-board pin.
                try:
                    connection.execute(
                        "ALTER TABLE admin_notes ADD COLUMN IF NOT EXISTS pinned INTEGER NOT NULL DEFAULT 0"
                    )
                except Exception:
                    pass
                return
            note_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(admin_notes)").fetchall()
            }
            if "pinned" not in note_columns:
                connection.execute(
                    "ALTER TABLE admin_notes ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0"
                )
            schema_row = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='admin_users'"
            ).fetchone()
            cols = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(admin_users)").fetchall()
            }
            if "display_name" not in cols:
                connection.execute("ALTER TABLE admin_users ADD COLUMN display_name TEXT")
            if schema_row and "'superadmin'" not in (schema_row["sql"] or ""):
                connection.executescript(
                    """
                    CREATE TABLE admin_users_new (
                        username TEXT PRIMARY KEY,
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL CHECK (role IN ('superadmin', 'admin', 'reviewer')),
                        active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
                        display_name TEXT,
                        created_at TEXT NOT NULL
                    );
                    INSERT INTO admin_users_new (username, password_hash, role, active, display_name, created_at)
                    SELECT username, password_hash, role, active, display_name, created_at FROM admin_users;
                    DROP TABLE admin_users;
                    ALTER TABLE admin_users_new RENAME TO admin_users;
                    """
                )

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    @classmethod
    def _hash_password(cls, password: str) -> str:
        salt = os.urandom(16)
        derived = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, cls._PBKDF2_ITERATIONS
        )
        return "pbkdf2_sha256${}${}${}".format(
            cls._PBKDF2_ITERATIONS,
            base64.b64encode(salt).decode("ascii"),
            base64.b64encode(derived).decode("ascii"),
        )

    @staticmethod
    def _verify_password(password: str, encoded: str) -> bool:
        try:
            algorithm, iterations, salt_b64, hash_b64 = encoded.split("$", 3)
            if algorithm != "pbkdf2_sha256":
                return False
            derived = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), base64.b64decode(salt_b64), int(iterations)
            )
            return hmac.compare_digest(derived, base64.b64decode(hash_b64))
        except (ValueError, TypeError):
            return False

    @staticmethod
    def _profile_for(username: str) -> dict[str, str] | None:
        return admin_profile(username)

    @classmethod
    def _resolve_role(cls, username: str, role: str | None) -> str | None:
        """Resolve a role without allowing anyone but admin0 to be superadmin."""
        normalized = _normalise_username(username)
        requested = role or "admin"
        if requested not in cls._VALID_ROLES:
            return None
        if normalized == SUPERADMIN_USERNAME:
            return "superadmin"
        if requested == "superadmin":
            return None
        return requested

    def bootstrap_admin(self, username: str, password: str) -> bool:
        """Create the first local admin from environment configuration once."""
        username = _normalise_username(username)
        role = self._resolve_role(username, "admin")
        if not username or not password or role is None:
            return False
        profile = self._profile_for(username)
        with self._connect() as connection:
            existing = connection.execute("SELECT 1 FROM admin_users LIMIT 1").fetchone()
            if existing:
                return False
            connection.execute(
                """INSERT INTO admin_users (username, password_hash, role, display_name, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    username,
                    self._hash_password(password),
                    role,
                    profile["display_name"] if profile else None,
                    self._now().isoformat(),
                ),
            )
        return True

    def ensure_admin(
        self,
        username: str,
        password: str,
        role: str | None = None,
        display_name: str | None = None,
    ) -> bool:
        """Create a named administrator if it does not already exist.

        Multiple reviewers can be provisioned from deployment secrets without
        replacing existing accounts or sharing a single login. Named accounts
        inherit their fixed role and display name from ``ADMIN_DIRECTORY``.
        """
        username = _normalise_username(username)
        resolved_role = self._resolve_role(username, role)
        if not username or not password or resolved_role is None:
            return False
        profile = self._profile_for(username)
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT 1 FROM admin_users WHERE username = ?", (username,)
            ).fetchone()
            if existing:
                return False
            connection.execute(
                "INSERT INTO admin_users (username, password_hash, role, display_name, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    username,
                    self._hash_password(password),
                    resolved_role,
                    display_name or (profile["display_name"] if profile else None),
                    self._now().isoformat(),
                ),
            )
        return True

    def sync_profile(
        self,
        username: str,
        display_name: str | None = None,
        role: str | None = None,
    ) -> None:
        """Update display name and/or role for an existing account."""
        normalized = _normalise_username(username)
        if not normalized:
            return
        resolved_role = None
        if role is not None:
            resolved_role = self._resolve_role(normalized, role)
        elif is_superadmin(normalized):
            resolved_role = "superadmin"
        with self._connect() as connection:
            if display_name is not None:
                connection.execute(
                    "UPDATE admin_users SET display_name = ? WHERE username = ?",
                    (display_name, normalized),
                )
            if resolved_role is not None:
                connection.execute(
                    "UPDATE admin_users SET role = ? WHERE username = ?",
                    (resolved_role, normalized),
                )

    def sync_named_admin_profiles(self) -> None:
        """Re-apply the named leadership directory to existing accounts.

        Deployment secrets may have created these accounts with a generic
        role before the hierarchy existed; this keeps admin0 in charge.
        """
        for username, profile in ADMIN_DIRECTORY.items():
            self.sync_profile(
                username, display_name=profile["display_name"], role=profile["role"]
            )

    def ensure_named_admin_hierarchy(self) -> None:
        """Migrate legacy accounts once without undoing later role changes."""
        with self._connect() as connection:
            done = connection.execute(
                "SELECT 1 FROM admin_meta WHERE key = 'named_hierarchy_synced'"
            ).fetchone()
        if done:
            return
        self.sync_named_admin_profiles()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO admin_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                ("named_hierarchy_synced", "1"),
            )

    def bootstrap_admin_hash(self, username: str, password_hash: str) -> bool:
        """Create the first local admin from a pre-generated PBKDF2 hash.

        This supports a project demo account without putting its plaintext
        password in source code. It never replaces an existing administrator.
        """
        username = _normalise_username(username)
        role = self._resolve_role(username, "admin")
        if not username or not password_hash or role is None:
            return False
        profile = self._profile_for(username)
        with self._connect() as connection:
            existing = connection.execute("SELECT 1 FROM admin_users LIMIT 1").fetchone()
            if existing:
                return False
            connection.execute(
                """INSERT INTO admin_users (username, password_hash, role, display_name, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    username,
                    password_hash,
                    role,
                    profile["display_name"] if profile else None,
                    self._now().isoformat(),
                ),
            )
        return True

    def configure_admin_hash(self, username: str, password_hash: str) -> None:
        """Create or update the configured project administrator.

        Used only for the explicit local demo account configuration.  Unlike
        ``bootstrap_admin_hash``, this also repairs an older record for the
        same configured username so a changed project password takes effect.
        """
        username = _normalise_username(username)
        role = self._resolve_role(username, "admin")
        if not username or not password_hash or role is None:
            raise ValueError("username and password hash are required")
        profile = self._profile_for(username)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO admin_users (username, password_hash, role, active, display_name, created_at)
                VALUES (?, ?, ?, 1, ?, ?)
                ON CONFLICT(username) DO UPDATE SET
                    password_hash = excluded.password_hash,
                    role = excluded.role,
                    display_name = excluded.display_name,
                    active = 1
                """,
                (
                    username,
                    password_hash,
                    role,
                    profile["display_name"] if profile else None,
                    self._now().isoformat(),
                ),
            )

    def has_users(self) -> bool:
        with self._connect() as connection:
            return connection.execute("SELECT 1 FROM admin_users LIMIT 1").fetchone() is not None

    def get_active_role(self, username: str) -> str | None:
        """Return the account's role if it exists and is active, else None."""
        normalized = username.strip().lower()
        if not normalized:
            return None
        with self._connect() as connection:
            row = connection.execute(
                "SELECT role, active FROM admin_users WHERE username = ?", (normalized,)
            ).fetchone()
        if not row or not row["active"]:
            return None
        return str(row["role"])

    @classmethod
    def validate_username(cls, username: str) -> str | None:
        """Normalize and validate an account username; return None if invalid."""
        normalized = username.strip().lower()
        if not cls._USERNAME_RE.match(normalized):
            return None
        return normalized

    @classmethod
    def validate_password(cls, password: str) -> str | None:
        """Return an error message if password does not meet minimum strength."""
        if len(password) < cls.MIN_PASSWORD_LENGTH:
            return "Password cannot be empty."
        return None

    def create_user(
        self, username: str, password: str, role: str = "reviewer", actor: str | None = None
    ) -> tuple[bool, str]:
        """Create a new admin or reviewer account with input validation."""
        normalized = self.validate_username(username)
        if not normalized:
            return False, "Username must be 2-32 characters (letters, digits, ., _, -)."
        password_error = self.validate_password(password)
        if password_error:
            return False, password_error
        profile = self._profile_for(normalized)
        resolved_role = profile["role"] if profile else self._resolve_role(normalized, role)
        if resolved_role is None:
            return False, "Role must be 'admin' or 'reviewer'."
        if actor is not None:
            actor_role = self.get_active_role(actor)
            if actor_role is None:
                return False, "Your account is not active."
            if not role_at_least(actor_role, "admin"):
                return False, "Only administrators can create team accounts."
            if role_at_least(resolved_role, "admin") and not role_at_least(actor_role, "superadmin"):
                return False, "Only the highest-authority administrator can create admins."
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT 1 FROM admin_users WHERE username = ?", (normalized,)
            ).fetchone()
            if existing:
                return False, f"Account '{normalized}' already exists."
            connection.execute(
                """INSERT INTO admin_users (username, password_hash, role, active, display_name, created_at)
                   VALUES (?, ?, ?, 1, ?, ?)""",
                (
                    normalized,
                    self._hash_password(password),
                    resolved_role,
                    profile["display_name"] if profile else None,
                    self._now().isoformat(),
                ),
            )
        if actor:
            self.audit(
                actor, "user_created", f"username={normalized}, role={resolved_role}"
            )
        return True, f"Created {resolved_role} account '{normalized}'."

    def get_user(self, username: str) -> sqlite3.Row | None:
        """Return one account with its display name and authority level."""
        normalized = _normalise_username(username)
        with self._connect() as connection:
            return connection.execute(
                """SELECT username, display_name, role, active, created_at
                   FROM admin_users WHERE username = ?""",
                (normalized,),
            ).fetchone()

    def list_users(self) -> list[sqlite3.Row]:
        """Return all configured admin and reviewer accounts."""
        with self._connect() as connection:
            return connection.execute(
                """SELECT username, display_name, role, active, created_at
                   FROM admin_users ORDER BY created_at ASC"""
            ).fetchall()

    def set_user_active(
        self, username: str, active: bool, actor: str | None = None
    ) -> tuple[bool, str]:
        """Enable or disable an account while protecting the last active admin."""
        normalized = _normalise_username(username)
        with self._connect() as connection:
            target = connection.execute(
                "SELECT role, active FROM admin_users WHERE username = ?", (normalized,)
            ).fetchone()
            if not target:
                return False, "Account not found."
            if not active and target["active"]:
                if normalized == SUPERADMIN_USERNAME:
                    privileged = connection.execute(
                        """SELECT COUNT(*) AS count FROM admin_users
                           WHERE role IN ('admin', 'superadmin') AND active = 1"""
                    ).fetchone()["count"]
                    if privileged <= 1:
                        return False, "Cannot disable the last active administrator."
                    return False, "The highest-authority administrator cannot be disabled."
                if target["role"] == "admin":
                    active_admins = connection.execute(
                        "SELECT COUNT(*) AS count FROM admin_users WHERE role = 'admin' AND active = 1"
                    ).fetchone()["count"]
                    if active_admins <= 1:
                        return False, "Cannot disable the last active administrator."
            if actor is not None:
                if normalized == _normalise_username(actor):
                    return False, "You cannot change your own account status."
                actor_role = self.get_active_role(actor)
                if actor_role is None:
                    return False, "Your account is not active."
                if not role_at_least(actor_role, "admin"):
                    return False, "Only administrators can manage accounts."
                if role_at_least(target["role"], "admin") and not role_at_least(
                    actor_role, "superadmin"
                ):
                    return False, "Only the highest-authority administrator can manage admins."
            connection.execute(
                "UPDATE admin_users SET active = ? WHERE username = ?",
                (1 if active else 0, normalized),
            )
        state = "enabled" if active else "disabled"
        if actor:
            self.audit(actor, f"user_{state}", f"username={normalized}")
        return True, f"Account '{normalized}' {state}."

    def is_superadmin_actor(self, actor: str | None) -> bool:
        """True when the actor is an active, highest-authority account."""
        actor_name = _normalise_username(actor or "")
        role = self.get_active_role(actor_name)
        return role is not None and is_superadmin(actor_name, role)

    def set_user_role(
        self, username: str, role: str, actor: str | None = None
    ) -> tuple[bool, str]:
        """Promote/demote reviewers and admins; highest authority only."""
        if not self.is_superadmin_actor(actor):
            return False, "Only the highest-authority administrator can change roles."
        normalized = _normalise_username(username)
        if normalized == SUPERADMIN_USERNAME:
            return False, "The highest-authority role cannot be changed."
        resolved_role = self._resolve_role(normalized, role)
        if resolved_role is None or resolved_role == "superadmin":
            return False, "Only 'admin' and 'reviewer' roles can be assigned."
        if normalized == _normalise_username(actor or ""):
            return False, "You cannot change your own role."
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE admin_users SET role = ? WHERE username = ?",
                (resolved_role, normalized),
            )
            if cursor.rowcount == 0:
                return False, "Account not found."
        self.audit(actor or "", "role_changed", f"username={normalized}, role={resolved_role}")
        return True, f"'{normalized}' is now a {resolved_role}."

    def reset_user_password(
        self, username: str, new_password: str, actor: str | None = None
    ) -> tuple[bool, str]:
        """Reset another account's password; highest authority only."""
        if not self.is_superadmin_actor(actor):
            return False, "Only the highest-authority administrator can reset passwords."
        normalized = _normalise_username(username)
        if normalized == _normalise_username(actor or ""):
            return False, "Use the change-password form for your own account."
        password_error = self.validate_password(new_password)
        if password_error:
            return False, password_error
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE admin_users SET password_hash = ? WHERE username = ?",
                (self._hash_password(new_password), normalized),
            )
            if cursor.rowcount == 0:
                return False, "Account not found."
        self.audit(actor or "", "password_reset_by_superadmin", f"username={normalized}")
        return True, f"Password reset for '{normalized}'."

    def update_password(
        self, username: str, new_password: str, actor: str | None = None
    ) -> tuple[bool, str]:
        """Update an existing account's password after checking minimum length."""
        password_error = self.validate_password(new_password)
        if password_error:
            return False, password_error
        normalized = username.strip().lower()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE admin_users SET password_hash = ? WHERE username = ?",
                (self._hash_password(new_password), normalized),
            )
            if cursor.rowcount == 0:
                return False, "Account not found."
        if actor:
            self.audit(actor, "password_updated", f"username={normalized}")
        return True, "Password updated."

    def add_note(self, author: str, content: str) -> tuple[bool, str]:
        """Add a shared admin note visible to all Control Room users."""
        cleaned = (content or "").strip()
        if not cleaned:
            return False, "Note cannot be empty."
        normalized = _normalise_username(author)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO admin_notes (author, content, created_at) VALUES (?, ?, ?)",
                (normalized, cleaned, self._now().isoformat()),
            )
        self.audit(normalized, "note_added")
        return True, "Note posted."

    def list_notes(self, limit: int = 100) -> list[Any]:
        """Return shared admin notes, newest first."""
        with self._connect() as connection:
            return connection.execute(
                """SELECT id, author, content, pinned, created_at
                   FROM admin_notes ORDER BY id DESC LIMIT ?""",
                (max(1, int(limit)),),
            ).fetchall()

    def add_custom_rule(
        self,
        section_number: int,
        phrase: str,
        weight: float,
        actor: str | None,
    ) -> tuple[bool, str]:
        """Add one deterministic fact-pattern rule (highest authority only)."""
        if not self.is_superadmin_actor(actor):
            return False, "Only the highest-authority administrator can edit custom rules."
        normalized_actor = _normalise_username(actor)
        clean_phrase = (phrase or "").strip().lower()
        if len(clean_phrase) < 3 or len(clean_phrase) > 120:
            return False, "Rule phrase must be 3-120 characters."
        try:
            section = int(section_number)
            rule_weight = float(weight)
        except (TypeError, ValueError):
            return False, "Invalid section or weight."
        if section <= 0 or not (1.0 <= rule_weight <= 12.0):
            return False, "Section must be positive and weight between 1 and 12."
        try:
            with self._connect() as connection:
                connection.execute(
                    """INSERT INTO admin_custom_rules
                       (section_number, phrase, weight, enabled, created_by, created_at)
                       VALUES (?, ?, ?, 1, ?, ?)""",
                    (
                        section,
                        clean_phrase,
                        rule_weight,
                        normalized_actor,
                        self._now().isoformat(),
                    ),
                )
        except Exception as exc:
            return False, f"Could not add rule (it may already exist): {exc}"
        self.audit(
            normalized_actor,
            "custom_rule_added",
            f"section={section} phrase={clean_phrase!r} weight={rule_weight:g}",
        )
        return True, f"Rule added for Section {section}: “{clean_phrase}” (weight {rule_weight:g})."

    def list_custom_rules(self, enabled_only: bool = False) -> list[Any]:
        """Return custom rules ordered by section and creation order."""
        sql = (
            "SELECT id, section_number, phrase, weight, enabled, created_by, created_at "
            "FROM admin_custom_rules"
        )
        if enabled_only:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY section_number, id"
        with self._connect() as connection:
            return connection.execute(sql).fetchall()

    def set_custom_rule_enabled(
        self, rule_id: int, enabled: bool, actor: str | None
    ) -> tuple[bool, str]:
        """Enable or disable one custom rule (highest authority only)."""
        if not self.is_superadmin_actor(actor):
            return False, "Only the highest-authority administrator can edit custom rules."
        normalized_actor = _normalise_username(actor)
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE admin_custom_rules SET enabled = ? WHERE id = ?",
                (1 if enabled else 0, int(rule_id)),
            )
            if cursor.rowcount == 0:
                return False, "Rule not found."
        self.audit(
            normalized_actor,
            "custom_rule_toggled",
            f"rule_id={rule_id} enabled={int(bool(enabled))}",
        )
        return True, "Rule enabled." if enabled else "Rule disabled."

    def delete_custom_rule(self, rule_id: int, actor: str | None) -> tuple[bool, str]:
        """Delete one custom rule (highest authority only)."""
        if not self.is_superadmin_actor(actor):
            return False, "Only the highest-authority administrator can edit custom rules."
        normalized_actor = _normalise_username(actor)
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM admin_custom_rules WHERE id = ?", (int(rule_id),)
            )
            if cursor.rowcount == 0:
                return False, "Rule not found."
        self.audit(normalized_actor, "custom_rule_deleted", f"rule_id={rule_id}")
        return True, "Rule deleted."

    def clear_custom_rules(self, actor: str | None) -> tuple[bool, str]:
        """Remove every custom rule and restore the baseline catalogue rules."""
        if not self.is_superadmin_actor(actor):
            return False, "Only the highest-authority administrator can edit custom rules."
        normalized_actor = _normalise_username(actor)
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM admin_custom_rules")
            removed = int(cursor.rowcount)
        self.audit(normalized_actor, "custom_rules_cleared", f"count={removed}")
        return True, f"Removed {removed} custom rule(s); baseline rules restored."

    def delete_note(self, note_id: int, actor: str, is_super: bool | None = None) -> tuple[bool, str]:
        """Delete a shared note if the actor is its author or a superadmin.

        Authority is rechecked against the live account role instead of
        trusting the optional ``is_super`` flag (kept for compatibility).
        """
        normalized = _normalise_username(actor)
        superuser = self.is_superadmin_actor(normalized)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT author FROM admin_notes WHERE id = ?", (int(note_id),)
            ).fetchone()
            if not row:
                return False, "Note not found."
            if not superuser and row["author"] != normalized:
                return False, "Only the author or superadmin can delete this note."
            connection.execute("DELETE FROM admin_notes WHERE id = ?", (int(note_id),))
        self.audit(normalized, "note_deleted", f"note_id={note_id}")
        return True, "Note deleted."

    def add_chat_message(self, sender: str, message: str) -> bool:
        """Persist a team chat message for the live Control Room chat."""
        cleaned = (message or "").strip()
        if not cleaned:
            return False
        normalized = _normalise_username(sender)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO admin_chat_messages (sender, message, created_at) VALUES (?, ?, ?)",
                (normalized, cleaned, self._now().isoformat()),
            )
        return True

    def list_chat_messages(self, limit: int = 40) -> list[Any]:
        """Return recent team chat messages in chronological order."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, sender, message, created_at FROM admin_chat_messages ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return list(reversed(rows))

    def change_own_password(
        self, username: str, current_password: str, new_password: str
    ) -> tuple[bool, str]:
        """Verify the current password and update it for a signed-in user."""
        normalized = username.strip().lower()
        if not current_password:
            return False, "Enter your current password."
        password_error = self.validate_password(new_password)
        if password_error:
            return False, password_error
        with self._connect() as connection:
            user = connection.execute(
                "SELECT password_hash, active FROM admin_users WHERE username = ?", (normalized,)
            ).fetchone()
            if not user or not user["active"] or not self._verify_password(
                current_password, user["password_hash"]
            ):
                return False, "Current password is incorrect."
            connection.execute(
                "UPDATE admin_users SET password_hash = ? WHERE username = ?",
                (self._hash_password(new_password), normalized),
            )
        self.audit(normalized, "password_changed")
        return True, "Your password has been updated."

    def audit_logs(
        self,
        action: str | None = None,
        username: str | None = None,
        limit: int = 50,
    ) -> list[sqlite3.Row]:
        """Return audit records, optionally filtered by action or account."""
        clauses: list[str] = []
        params: list[object] = []
        if action:
            clauses.append("action LIKE ?")
            params.append(f"%{action.strip()}%")
        if username:
            clauses.append("username LIKE ?")
            params.append(f"%{_normalise_username(username)}%")
        query = "SELECT id, username, action, details, created_at FROM admin_audit_log"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._connect() as connection:
            return connection.execute(query, params).fetchall()

    def recent_audit_logs(self, limit: int = 50) -> list[sqlite3.Row]:
        """Return the most recent security and review audit log records."""
        return self.audit_logs(limit=limit)

    def _failed_attempts(self, username: str) -> int:
        cutoff = (self._now() - timedelta(minutes=self.LOCKOUT_MINUTES)).isoformat()
        with self._connect() as connection:
            row = connection.execute(
                """SELECT COUNT(*) AS count FROM admin_login_attempts
                   WHERE username = ? AND success = 0 AND attempted_at >= ?""",
                (username, cutoff),
            ).fetchone()
        return int(row["count"])

    def audit(self, username: str, action: str, details: str | None = None) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO admin_audit_log (username, action, details, created_at) VALUES (?, ?, ?, ?)",
                (username, action, details, self._now().isoformat()),
            )

    def authenticate(self, username: str, password: str) -> tuple[bool, str | None, str]:
        username = username.strip().lower()
        if not username or not password:
            return False, None, "Enter both username and password."
        if self._failed_attempts(username) >= self.MAX_FAILED_ATTEMPTS:
            self.audit(username, "login_rate_limited")
            return False, None, "Too many failed attempts. Try again in 15 minutes."
        with self._connect() as connection:
            user = connection.execute(
                "SELECT password_hash, role, active FROM admin_users WHERE username = ?", (username,)
            ).fetchone()
            valid = bool(user and user["active"] and self._verify_password(password, user["password_hash"]))
            connection.execute(
                "INSERT INTO admin_login_attempts (username, success, attempted_at) VALUES (?, ?, ?)",
                (username, int(valid), self._now().isoformat()),
            )
        if valid:
            self.audit(username, "login_success")
            return True, str(user["role"]), ""
        self.audit(username, "login_failed")
        return False, None, "Invalid username or password."
