"""Tests for Judex admin authentication, feedback queue, and separated UI."""

from __future__ import annotations

import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from judex.feedback import AdminAuthRepository, FeedbackRepository, is_superadmin


def test_bootstrap_and_authenticate_flow(tmp_path: Path) -> None:
    db = tmp_path / "judex.db"
    auth = AdminAuthRepository(db)
    assert not auth.has_users()

    assert auth.bootstrap_admin("Admin0", "strongpass123")
    assert auth.has_users()
    assert not auth.bootstrap_admin("other", "anotherpass123")

    ok, role, msg = auth.authenticate("admin0", "strongpass123")
    assert ok and role == "superadmin" and msg == ""
    assert auth.get_user("admin0")["display_name"] == "J Nagul"

    ok_bad, role_bad, msg_bad = auth.authenticate("admin0", "wrongpass")
    assert not ok_bad and role_bad is None and "Invalid" in msg_bad


def test_create_user_validation_and_roles(tmp_path: Path) -> None:
    auth = AdminAuthRepository(tmp_path / "judex.db")
    auth.bootstrap_admin("leadadmin", "leadpass123")

    assert not auth.create_user("a", "validpass123", role="reviewer", actor="leadadmin")[0]
    assert not auth.create_user("reviewer1", "short", role="reviewer", actor="leadadmin")[0]
    assert not auth.create_user("reviewer1", "validpass123", role="superuser", actor="leadadmin")[0]

    ok, _ = auth.create_user("reviewer1", "validpass123", role="reviewer", actor="leadadmin")
    assert ok
    assert not auth.create_user("reviewer1", "validpass123", role="reviewer", actor="leadadmin")[0]

    auth_ok, role, _ = auth.authenticate("reviewer1", "validpass123")
    assert auth_ok and role == "reviewer"


def test_rate_limiting_and_audit_log(tmp_path: Path) -> None:
    auth = AdminAuthRepository(tmp_path / "judex.db")
    auth.bootstrap_admin("admin0", "correctpass123")

    for _ in range(auth.MAX_FAILED_ATTEMPTS):
        ok, _, _ = auth.authenticate("admin0", "wrong")
        assert not ok

    locked, _, msg = auth.authenticate("admin0", "correctpass123")
    assert not locked
    assert "Too many failed attempts" in msg

    actions = [row["action"] for row in auth.recent_audit_logs(limit=20)]
    assert "login_rate_limited" in actions
    assert "login_failed" in actions


def test_set_user_active_protects_last_admin(tmp_path: Path) -> None:
    auth = AdminAuthRepository(tmp_path / "judex.db")
    auth.bootstrap_admin("admin0", "correctpass123")
    auth.create_user("rev1", "reviewerpass1", role="reviewer", actor="admin0")

    ok_disable_rev, _ = auth.set_user_active("rev1", False, actor="admin0")
    assert ok_disable_rev
    assert auth.get_active_role("rev1") is None
    assert not auth.authenticate("rev1", "reviewerpass1")[0]

    ok_disable_last_admin, err = auth.set_user_active("admin0", False, actor="admin0")
    assert not ok_disable_last_admin
    assert "last active administrator" in err


def test_change_own_password(tmp_path: Path) -> None:
    auth = AdminAuthRepository(tmp_path / "judex.db")
    auth.bootstrap_admin("admin0", "oldpassword1")

    ok_bad, _ = auth.change_own_password("admin0", "wrongcurrent", "newpassword1")
    assert not ok_bad

    ok_short, _ = auth.change_own_password("admin0", "oldpassword1", "123")
    assert not ok_short

    ok_good, _ = auth.change_own_password("admin0", "oldpassword1", "newpassword1")
    assert ok_good
    assert not auth.authenticate("admin0", "oldpassword1")[0]
    assert auth.authenticate("admin0", "newpassword1")[0]


def test_feedback_queue_and_history_transitions(tmp_path: Path) -> None:
    repo = FeedbackRepository(tmp_path / "judex.db")
    repo.submit(
        input_text="Someone stole my phone from my pocket on the bus",
        suggested_section=303,
        selected_section=303,
        verdict="correct",
        suggested_classifier="Theft & snatching",
        selected_classifier="Theft & snatching",
        classifier_verdict="correct",
    )
    pending = repo.pending()
    assert len(pending) == 1
    item_id = pending[0]["id"]

    repo.set_status(item_id, "approved")
    assert repo.count_by_status("pending") == 0
    assert len(repo.list_by_status("approved")) == 1
    assert len(repo.approved_training_examples()) == 1

    repo.set_status(item_id, "pending")
    assert repo.count_by_status("pending") == 1
    assert len(repo.approved_training_examples()) == 0


def test_app_website_login_dialog_and_view_separation(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "test_app.db"
    monkeypatch.setenv("JUDEX_DB_PATH", str(db_path))
    auth = AdminAuthRepository(db_path)
    auth.create_user("webadmin", "webadmin1234", role="admin")

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.sidebar) == 0
    assert "Admin Login" in [btn.label for btn in at.button]
    assert len(at.text_area) == 1

    # Clicking Admin Login opens the website sign-in dialog with blank username.
    next(btn for btn in at.button if btn.label == "Admin Login").click().run()
    assert not at.exception
    username_input = next(ti for ti in at.text_input if ti.label == "Username")
    assert username_input.value == ""
    assert "Sign in" in [btn.label for btn in at.button]

    # Simulate the authenticated Control Room session and verify view separation.
    at.session_state["admin_username"] = "webadmin"
    at.session_state["admin_role"] = "admin"
    at.session_state["admin_session_expires_at"] = time.time() + 1800
    at.session_state["view_mode"] = "admin"
    at.run()

    assert not at.exception
    assert len(at.sidebar) == 0
    # Public complaint text area is hidden in Control Room mode so the UIs do not clash;
    # only the shared Notes composer remains.
    assert [area.label for area in at.text_area] == ["New note"]
    assert "← Complaint Analyser" in [btn.label for btn in at.button]
    assert "Log out" in [btn.label for btn in at.button]

    # Switch back to Complaint Analyser while staying signed in.
    next(btn for btn in at.button if btn.label == "← Complaint Analyser").click().run()
    assert not at.exception
    assert "Describe what happened" in [area.label for area in at.text_area]
    assert "Control Room (0)" in [btn.label for btn in at.button]

    # Log out returns to public state.
    next(btn for btn in at.button if btn.label == "Log out").click().run()
    assert not at.exception
    assert "Admin Login" in [btn.label for btn in at.button]


def test_app_first_time_setup_without_secrets(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "fresh_deploy.db"
    monkeypatch.setenv("JUDEX_DB_PATH", str(db_path))
    for key in (
        "JUDEX_ADMIN_PASSWORD",
        "JUDEX_ADMIN_USERNAME",
        "JUDEX_ADMIN_PASSWORD_HASH",
        "JUDEX_SECOND_ADMIN_PASSWORD",
        "JUDEX_SECOND_ADMIN_USERNAME",
        "JUDEX_THIRD_ADMIN_PASSWORD",
        "JUDEX_THIRD_ADMIN_USERNAME",
        "JUDEX_FOURTH_ADMIN_PASSWORD",
        "JUDEX_FOURTH_ADMIN_USERNAME",
    ):
        monkeypatch.delenv(key, raising=False)
    # Simulate a deployed website with no .streamlit/secrets.toml file.
    import streamlit as st
    monkeypatch.setattr(st, "secrets", {})

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception
    next(btn for btn in at.button if btn.label == "Admin Login").click().run()
    assert not at.exception

    labels = [ti.label for ti in at.text_input]
    assert "Admin username" in labels
    assert "Password" in labels
    assert "Confirm password" in labels
    assert "Create Admin & Sign In" in [btn.label for btn in at.button]


def test_app_bootstraps_additional_configured_admins(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "multi_admins.db"
    monkeypatch.setenv("JUDEX_DB_PATH", str(db_path))
    monkeypatch.setenv("JUDEX_ADMIN_USERNAME", "admin0")
    monkeypatch.setenv("JUDEX_ADMIN_PASSWORD", "sharedpass123")
    monkeypatch.setenv("JUDEX_SECOND_ADMIN_USERNAME", "admin1")
    monkeypatch.setenv("JUDEX_SECOND_ADMIN_PASSWORD", "sharedpass123")
    monkeypatch.setenv("JUDEX_THIRD_ADMIN_USERNAME", "admin2")
    monkeypatch.setenv("JUDEX_THIRD_ADMIN_PASSWORD", "sharedpass123")
    monkeypatch.setenv("JUDEX_FOURTH_ADMIN_USERNAME", "admin3")
    monkeypatch.setenv("JUDEX_FOURTH_ADMIN_PASSWORD", "sharedpass123")

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception

    auth = AdminAuthRepository(db_path)
    usernames = {row["username"] for row in auth.list_users()}
    assert {"admin0", "admin1", "admin2", "admin3"}.issubset(usernames)
    expected_roles = {
        "admin0": "superadmin",
        "admin1": "admin",
        "admin2": "admin",
        "admin3": "admin",
    }
    expected_names = {
        "admin0": "J Nagul",
        "admin1": "Navneet Padmaraj",
        "admin2": "Akash Jain",
        "admin3": "Kabir Gupta",
    }
    for user, expected_role in expected_roles.items():
        ok, role, _ = auth.authenticate(user, "sharedpass123")
        assert ok and role == expected_role
        assert auth.get_user(user)["display_name"] == expected_names[user]


def test_named_admin_hierarchy_and_superadmin_exclusives(tmp_path: Path) -> None:
    auth = AdminAuthRepository(tmp_path / "hierarchy.db")
    for username in ("admin0", "admin1", "admin2", "admin3"):
        assert auth.ensure_admin(username, f"{username}pass1")
    auth.sync_named_admin_profiles()

    assert auth.get_active_role("admin0") == "superadmin"
    assert auth.get_active_role("admin1") == "admin"
    assert auth.is_superadmin_actor("admin0")
    assert not auth.is_superadmin_actor("admin1")
    assert is_superadmin("admin0", "superadmin")
    assert not is_superadmin("admin1", "admin")

    # Roles are fixed: admin0 cannot be demoted and nobody else can be elevated.
    auth.sync_profile("admin0", role="reviewer")
    assert auth.get_active_role("admin0") == "superadmin"
    assert not auth.create_user("extra_admin", "extrapass1", role="superadmin", actor="admin0")[0]
    assert not auth.set_user_role("admin1", "superadmin", actor="admin0")[0]
    assert not auth.set_user_active("admin0", False, actor="admin0")[0]

    assert auth.create_user("reviewer9", "reviewerpass1", role="reviewer", actor="admin1")[0]
    assert not auth.create_user("extra_admin", "extrapass1", role="admin", actor="admin1")[0]
    assert not auth.reset_user_password("admin1", "newpassword1", actor="admin1")[0]
    assert auth.reset_user_password("admin1", "newpassword1", actor="admin0")[0]
    assert auth.authenticate("admin1", "newpassword1")[0]
    assert auth.set_user_role("admin1", "reviewer", actor="admin0")[0]
    assert auth.get_active_role("admin1") == "reviewer"

    assert any(
        row["action"] == "password_reset_by_superadmin"
        for row in auth.audit_logs(action="password_reset", limit=20)
    )


def test_feedback_insights_search_and_maintenance(tmp_path: Path) -> None:
    repo = FeedbackRepository(tmp_path / "insights.db")
    for _ in range(3):
        repo.submit(
            input_text="Someone stole my phone from my pocket on the bus",
            suggested_section=303,
            selected_section=303,
            verdict="correct",
            suggested_classifier="Theft",
            selected_classifier="Theft",
            classifier_verdict="correct",
        )
    item_ids = [row["id"] for row in repo.pending()]
    repo.set_status(item_ids[0], "approved")
    repo.set_status(item_ids[1], "rejected")

    assert repo.status_summary() == {"approved": 1, "pending": 1, "rejected": 1}
    assert len(repo.search("stole")) == 3
    assert len(repo.search("stole", status="approved")) == 1
    assert not repo.search("%")  # LIKE wildcards in user input stay literal
    assert repo.verdict_breakdown() == [("correct", 3)]
    assert repo.activity_by_day(7)[-1][1] == 3
    assert repo.breakdown("selected_section", "approved") == [("303", 1)]
    assert repo.delete_by_ids([item_ids[2]]) == 1
    assert repo.count_by_status("pending") == 0


def test_app_superadmin_console_only_for_admin0(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "console.db"
    monkeypatch.setenv("JUDEX_DB_PATH", str(db_path))
    auth = AdminAuthRepository(db_path)
    auth.ensure_admin("admin0", "admin0pass1")
    auth.ensure_admin("admin1", "admin1pass1")
    auth.sync_named_admin_profiles()

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception

    at.session_state["admin_username"] = "admin0"
    at.session_state["admin_role"] = "superadmin"
    at.session_state["admin_session_expires_at"] = time.time() + 1800
    at.session_state["view_mode"] = "admin"
    at.run()
    assert not at.exception
    tab_labels = [tab.label for tab in at.tabs]
    assert "Superadmin Console" in tab_labels
    assert "Purge rejected feedback" in [button.label for button in at.button]
    assert {
        "Model Tarot",
        "Guess the BNS Section",
        "Note Wall extras",
        "Rubber-stamp actions",
        "The Mentalist",
    }.issubset({toggle.label for toggle in at.toggle})

    at.session_state["admin_username"] = "admin1"
    at.session_state["admin_role"] = "admin"
    at.run()
    assert not at.exception
    assert "Superadmin Console" not in [tab.label for tab in at.tabs]


def test_shared_admin_notes_are_visible_to_team(tmp_path: Path) -> None:
    auth = AdminAuthRepository(tmp_path / "notes.db")
    for username in ("admin0", "admin1", "admin2"):
        assert auth.ensure_admin(username, f"{username}pass1")
    auth.sync_named_admin_profiles()

    assert not auth.add_note("admin1", "   ")[0]
    assert auth.add_note("admin1", "Handover: queue reviewed")[0]
    assert auth.add_note("admin0", "Decision: keep the board open")[0]
    notes = auth.list_notes()
    assert len(notes) == 2
    assert notes[0]["author"] == "admin0"
    assert "keep the board open" in notes[0]["content"]

    # A non-author cannot delete, even if the UI passes a forged super flag.
    assert not auth.delete_note(notes[1]["id"], "admin2")[0]
    auth.add_note("admin2", "Only mine")
    own_note_id = auth.list_notes()[0]["id"]
    assert not auth.delete_note(own_note_id, "admin1", is_super=True)[0]
    assert auth.delete_note(own_note_id, "admin2")[0]
    assert auth.delete_note(notes[1]["id"], "admin0")[0]
    assert len(auth.list_notes()) == 1

    actions = [row["action"] for row in auth.audit_logs(limit=50)]
    assert "note_added" in actions
    assert "note_deleted" in actions


def test_app_notes_tab_is_open_to_all_control_room_roles(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "notes_ui.db"
    monkeypatch.setenv("JUDEX_DB_PATH", str(db_path))
    auth = AdminAuthRepository(db_path)
    auth.ensure_admin("admin0", "admin0pass1")
    auth.ensure_admin("admin1", "admin1pass1")
    auth.sync_named_admin_profiles()

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception

    at.session_state["admin_username"] = "admin1"
    at.session_state["admin_role"] = "admin"
    at.session_state["admin_session_expires_at"] = time.time() + 1800
    at.session_state["view_mode"] = "admin"
    at.run()
    assert not at.exception
    assert "Notes" in [tab.label for tab in at.tabs]

    next(area for area in at.text_area if area.label == "New note").set_value(
        "UI shared note"
    ).run()
    assert not at.exception
    next(button for button in at.button if button.label == "Post note").click().run()
    assert not at.exception
    assert any("UI shared note" in note["content"] for note in auth.list_notes())

    at.session_state["admin_role"] = "reviewer"
    at.run()
    assert not at.exception
    assert "Notes" in [tab.label for tab in at.tabs]
