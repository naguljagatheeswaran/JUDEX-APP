"""Regression checks for the public click-to-open left drawer and admin left rail."""

import time
from pathlib import Path

from streamlit.testing.v1 import AppTest


def _app(tmp_path: Path, monkeypatch) -> AppTest:
    monkeypatch.setenv("JUDEX_DB_PATH", str(tmp_path / "edge_nav.db"))
    at = AppTest.from_file("app.py", default_timeout=90)
    at.run()
    assert not at.exception
    return at


def _login(at: AppTest, username: str, role: str) -> None:
    at.session_state["admin_username"] = username
    at.session_state["admin_role"] = role
    at.session_state["admin_session_expires_at"] = time.time() + 1800
    at.session_state["view_mode"] = "admin"
    at.run()
    assert not at.exception


def test_public_left_drawer_and_anchors(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch)
    html = " ".join(block.value for block in at.markdown)
    assert '<details class="public-edge-drawer"' in html
    assert "☰ Quick tools" in html
    for target in (
        "page-top",
        "analyse-box",
        "sample-chips",
        "demo-presets",
        "guided-intake",
        "results",
        "helplines",
        "evidence-checklist",
        "summary-download",
        "bns-lookup",
        "legal-notice",
    ):
        assert f'id="{target}"' in html
        assert f'href="#{target}"' in html
    assert len(at.sidebar) == 0


def test_admin_left_rail_replaces_centre_options(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch)
    _login(at, "admin1", "admin")
    labels = [button.label for button in at.button]
    for section in (
        "Overview",
        "Notes",
        "Reviewed History",
        "Model Evaluation",
        "Team & Security",
    ):
        assert section in labels
    assert any(label.startswith("Review Queue (") for label in labels)
    assert "Superadmin Console" not in labels
    assert len(at.sidebar) == 0

    html = " ".join(block.value for block in at.markdown)
    assert ".st-key-admin_left_rail .stButton > button" in html
    assert "admin_active_tab" in at.session_state
    at.button(key="admin_rail_nav_5").click().run()
    assert not at.exception
    assert at.session_state["admin_active_tab"] == "Notes"


def test_superadmin_rail_and_purple_theme_only_for_admin0(
    tmp_path: Path, monkeypatch
) -> None:
    at = _app(tmp_path, monkeypatch)
    _login(at, "admin0", "superadmin")
    assert "Superadmin Console" in [button.label for button in at.button]
    html = " ".join(block.value for block in at.markdown)
    assert "background:linear-gradient(160deg,rgba(24,11,43,.96)" in html

    _login(at, "admin1", "admin")
    assert "Superadmin Console" not in [button.label for button in at.button]
    html = " ".join(block.value for block in at.markdown)
    assert "background:linear-gradient(160deg,rgba(24,11,43,.96)" not in html
