"""Regression checks for the superadmin Code & Example Studio."""

import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from judex.feedback import AdminAuthRepository, FeedbackRepository


def _open_superadmin_console(at: AppTest) -> None:
    at.session_state["admin_username"] = "admin0"
    at.session_state["admin_role"] = "superadmin"
    at.session_state["admin_session_expires_at"] = time.time() + 1800
    at.session_state["view_mode"] = "admin"
    at.run()
    assert not at.exception


def test_approved_example_persists_for_both_trainers(tmp_path: Path) -> None:
    repo = FeedbackRepository(tmp_path / "studio.db")
    text = "Someone bypassed OTP verification and drained money from my bank account online."
    repo.add_approved_example(text, 318, "Cyber Fraud")

    assert repo.count_by_status("approved") == 1
    assert (text, 318) in repo.approved_training_examples()
    assert (text, "Cyber Fraud") in repo.approved_classifier_examples()


def test_superadmin_studio_visible_only_to_admin0(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "studio_ui.db"
    monkeypatch.setenv("JUDEX_DB_PATH", str(db_path))
    auth = AdminAuthRepository(db_path)
    auth.ensure_admin("admin0", "admin0pass1")
    auth.ensure_admin("admin1", "admin1pass1")
    auth.sync_named_admin_profiles()

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception

    _open_superadmin_console(at)
    tab_labels = [tab.label for tab in at.tabs]
    assert {"Read-only code viewer", "Live example studio", "Live test runner"}.issubset(tab_labels)
    assert "Project file" in [box.label for box in at.selectbox]
    assert "Complaint text" in [area.label for area in at.text_area]
    assert "Test complaint narrative" in [area.label for area in at.text_area]

    at.selectbox(key="studio_code_file").select("app.py").run()
    assert not at.exception
    assert any("def render_admin_workspace" in block.value for block in at.code)

    at.session_state["admin_username"] = "admin1"
    at.session_state["admin_role"] = "admin"
    at.run()
    assert not at.exception
    assert "Read-only code viewer" not in [tab.label for tab in at.tabs]
    assert "Live example studio" not in [tab.label for tab in at.tabs]


def test_studio_adds_approved_example_and_inspects_signals(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "studio_submit.db"
    monkeypatch.setenv("JUDEX_DB_PATH", str(db_path))
    auth = AdminAuthRepository(db_path)
    auth.ensure_admin("admin0", "admin0pass1")
    auth.sync_named_admin_profiles()

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception
    _open_superadmin_console(at)

    narrative = "Two men on a motorcycle snatched my gold chain from my neck and rode away."
    at.text_area(key="studio_example_text").set_value(narrative)
    at.selectbox(key="studio_example_category").select("Theft")
    section_box = at.selectbox(key="studio_example_section")
    section_option = next(
        option
        for option in section_box.options
        if str(option).startswith("303 — ")
    )
    section_box.select(section_option)
    at.button(key="studio_example_submit").click().run()
    assert not at.exception

    repo = FeedbackRepository(db_path)
    assert repo.count_by_status("approved") == 1
    assert (narrative, 303) in repo.approved_training_examples()
    assert (narrative, "Theft") in repo.approved_classifier_examples()
    assert any(
        row["action"] == "studio_example_added"
        for row in auth.audit_logs(limit=20)
    )

    at.text_area(key="studio_test_narrative").set_value(narrative).run()
    assert not at.exception
