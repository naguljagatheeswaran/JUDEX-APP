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


class FeedbackRepository:
    """Persist user feedback locally and expose approved records for training."""

    _VALID_STATUSES = frozenset({"pending", "approved", "rejected"})

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialise(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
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
    MIN_PASSWORD_LENGTH = 8
    _PBKDF2_ITERATIONS = 600_000
    _VALID_ROLES = frozenset({"admin", "reviewer"})
    _USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,31}$")

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialise(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS admin_users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'reviewer')),
                    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS admin_login_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    success INTEGER NOT NULL CHECK (success IN (0, 1)),
                    attempted_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS admin_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT,
                    created_at TEXT NOT NULL
                );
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

    def bootstrap_admin(self, username: str, password: str) -> bool:
        """Create the first local admin from environment configuration once."""
        username = username.strip().lower()
        if not username or not password:
            return False
        with self._connect() as connection:
            existing = connection.execute("SELECT 1 FROM admin_users LIMIT 1").fetchone()
            if existing:
                return False
            connection.execute(
                "INSERT INTO admin_users (username, password_hash, role, created_at) VALUES (?, ?, 'admin', ?)",
                (username, self._hash_password(password), self._now().isoformat()),
            )
        return True

    def ensure_admin(self, username: str, password: str) -> bool:
        """Create a named administrator if it does not already exist.

        Multiple reviewers can be provisioned from deployment secrets without
        replacing existing accounts or sharing a single login.
        """
        username = username.strip().lower()
        if not username or not password:
            return False
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT 1 FROM admin_users WHERE username = ?", (username,)
            ).fetchone()
            if existing:
                return False
            connection.execute(
                "INSERT INTO admin_users (username, password_hash, role, created_at) VALUES (?, ?, 'admin', ?)",
                (username, self._hash_password(password), self._now().isoformat()),
            )
        return True

    def bootstrap_admin_hash(self, username: str, password_hash: str) -> bool:
        """Create the first local admin from a pre-generated PBKDF2 hash.

        This supports a project demo account without putting its plaintext
        password in source code. It never replaces an existing administrator.
        """
        username = username.strip().lower()
        if not username or not password_hash:
            return False
        with self._connect() as connection:
            existing = connection.execute("SELECT 1 FROM admin_users LIMIT 1").fetchone()
            if existing:
                return False
            connection.execute(
                "INSERT INTO admin_users (username, password_hash, role, created_at) VALUES (?, ?, 'admin', ?)",
                (username, password_hash, self._now().isoformat()),
            )
        return True

    def configure_admin_hash(self, username: str, password_hash: str) -> None:
        """Create or update the configured project administrator.

        Used only for the explicit local demo account configuration.  Unlike
        ``bootstrap_admin_hash``, this also repairs an older record for the
        same configured username so a changed project password takes effect.
        """
        username = username.strip().lower()
        if not username or not password_hash:
            raise ValueError("username and password hash are required")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO admin_users (username, password_hash, role, active, created_at)
                VALUES (?, ?, 'admin', 1, ?)
                ON CONFLICT(username) DO UPDATE SET
                    password_hash = excluded.password_hash,
                    role = 'admin',
                    active = 1
                """,
                (username, password_hash, self._now().isoformat()),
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
            return f"Password must be at least {cls.MIN_PASSWORD_LENGTH} characters."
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
        if role not in self._VALID_ROLES:
            return False, "Role must be 'admin' or 'reviewer'."
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT 1 FROM admin_users WHERE username = ?", (normalized,)
            ).fetchone()
            if existing:
                return False, f"Account '{normalized}' already exists."
            connection.execute(
                "INSERT INTO admin_users (username, password_hash, role, active, created_at) VALUES (?, ?, ?, 1, ?)",
                (normalized, self._hash_password(password), role, self._now().isoformat()),
            )
        if actor:
            self.audit(actor, "user_created", f"username={normalized}, role={role}")
        return True, f"Created {role} account '{normalized}'."

    def list_users(self) -> list[sqlite3.Row]:
        """Return all configured admin and reviewer accounts."""
        with self._connect() as connection:
            return connection.execute(
                "SELECT username, role, active, created_at FROM admin_users ORDER BY created_at ASC"
            ).fetchall()

    def set_user_active(
        self, username: str, active: bool, actor: str | None = None
    ) -> tuple[bool, str]:
        """Enable or disable an account while protecting the last active admin."""
        normalized = username.strip().lower()
        with self._connect() as connection:
            target = connection.execute(
                "SELECT role, active FROM admin_users WHERE username = ?", (normalized,)
            ).fetchone()
            if not target:
                return False, "Account not found."
            if not active and target["role"] == "admin" and target["active"]:
                active_admins = connection.execute(
                    "SELECT COUNT(*) AS count FROM admin_users WHERE role = 'admin' AND active = 1"
                ).fetchone()["count"]
                if active_admins <= 1:
                    return False, "Cannot disable the last active administrator."
            connection.execute(
                "UPDATE admin_users SET active = ? WHERE username = ?",
                (1 if active else 0, normalized),
            )
        state = "enabled" if active else "disabled"
        if actor:
            self.audit(actor, f"user_{state}", f"username={normalized}")
        return True, f"Account '{normalized}' {state}."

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

    def recent_audit_logs(self, limit: int = 50) -> list[sqlite3.Row]:
        """Return the most recent security and review audit log records."""
        with self._connect() as connection:
            return connection.execute(
                "SELECT id, username, action, details, created_at FROM admin_audit_log ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()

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
