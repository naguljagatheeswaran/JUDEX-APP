"""Regression checks for the admin0-only purple/obsidian theme."""

import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from judex.feedback import AdminAuthRepository


def test_purple_theme_only_for_superadmin(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "theme.db"
    monkeypatch.setenv("JUDEX_DB_PATH", str(db_path))
    auth = AdminAuthRepository(db_path)
    auth.ensure_admin("admin0", "admin0pass1")
    auth.ensure_admin("admin1", "admin1pass1")
    auth.sync_named_admin_profiles()

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception
    assert not any("#0b0514" in block.value for block in at.markdown)

    at.session_state["admin_username"] = "admin0"
    at.session_state["admin_role"] = "superadmin"
    at.session_state["admin_session_expires_at"] = time.time() + 1800
    at.session_state["view_mode"] = "admin"
    at.run()
    assert not at.exception
    assert any("#0b0514" in block.value for block in at.markdown)
    assert any("superadmin-portal" in block.value for block in at.markdown)
    assert any("Supreme authority console" in block.value for block in at.markdown)

    at.session_state["admin_username"] = "admin1"
    at.session_state["admin_role"] = "admin"
    at.run()
    assert not at.exception
    assert not any("#0b0514" in block.value for block in at.markdown)
    assert not any("superadmin-portal" in block.value for block in at.markdown)
