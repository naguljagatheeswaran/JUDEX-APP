"""Regression checks for the superadmin Custom Rules Editor."""

import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from judex.feedback import AdminAuthRepository
from judex.matcher import BNSMatcher


def _auth(database_path: Path) -> AdminAuthRepository:
    auth = AdminAuthRepository(database_path)
    auth.ensure_admin("admin0", "admin0pass1", role="superadmin")
    auth.ensure_admin("admin1", "admin1pass1", role="admin")
    auth.sync_named_admin_profiles()
    return auth


def _open_superadmin_console(at: AppTest) -> None:
    at.session_state["admin_username"] = "admin0"
    at.session_state["admin_role"] = "superadmin"
    at.session_state["admin_session_expires_at"] = time.time() + 1800
    at.session_state["view_mode"] = "admin"
    at.run()
    assert not at.exception


def test_custom_rules_authority_and_persistence(tmp_path: Path) -> None:
    auth = _auth(tmp_path / "rules.db")
    phrase = "threatened to leak my private photos"

    assert not auth.add_custom_rule(351, phrase, 9, "admin1")[0]
    assert auth.add_custom_rule(351, phrase, 9, "admin0")[0]

    rules = auth.list_custom_rules(enabled_only=True)
    assert len(rules) == 1
    assert int(rules[0]["section_number"]) == 351
    assert float(rules[0]["weight"]) == 9.0
    assert not auth.add_custom_rule(351, phrase, 9, "admin0")[0]

    rule_id = int(rules[0]["id"])
    assert auth.set_custom_rule_enabled(rule_id, False, "admin0")[0]
    assert auth.list_custom_rules(enabled_only=True) == []
    assert auth.set_custom_rule_enabled(rule_id, True, "admin0")[0]
    assert auth.delete_custom_rule(rule_id, "admin0")[0]
    assert auth.list_custom_rules() == []

    actions = [row["action"] for row in auth.audit_logs(limit=20)]
    assert "custom_rule_added" in actions
    assert "custom_rule_toggled" in actions
    assert "custom_rule_deleted" in actions


def test_custom_rule_changes_matcher_ranking() -> None:
    narrative = (
        "The landlord said he would publish my private photographs online unless I paid him."
    )
    phrase = "publish my private photographs"
    baseline = BNSMatcher().rank(narrative, limit=5)
    boosted = BNSMatcher(extra_rules={351: ((phrase, 12.0),)}).rank(narrative, limit=5)

    assert any(phrase in match.matched_terms for match in boosted)
    base_351 = next((match for match in baseline if match.section.number == 351), None)
    boosted_351 = next((match for match in boosted if match.section.number == 351), None)
    assert boosted_351 is not None
    assert boosted_351.confidence > (base_351.confidence if base_351 else 0)


def test_app_custom_rules_editor_live(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "rules_ui.db"
    monkeypatch.setenv("JUDEX_DB_PATH", str(db_path))
    _auth(db_path)

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception
    _open_superadmin_console(at)

    assert "Custom rules editor" in [tab.label for tab in at.tabs]
    phrase = "publish my private photographs"
    at.text_input(key="custom_rule_phrase").set_value(phrase)
    section_box = at.selectbox(key="custom_rule_section")
    section_option = next(
        option for option in section_box.options if str(option).startswith("351 — ")
    )
    section_box.select(section_option)
    at.slider(key="custom_rule_weight").set_value(12.0)
    at.button(key="custom_rule_submit").click().run()
    assert not at.exception

    rules = AdminAuthRepository(db_path).list_custom_rules()
    assert len(rules) == 1
    assert int(rules[0]["section_number"]) == 351
    assert rules[0]["phrase"] == phrase

    at.text_area(key="studio_test_narrative").set_value(
        "The landlord said he would publish my private photographs online unless I paid him."
    ).run()
    assert not at.exception
    assert any(phrase in str(frame.value.to_string()) for frame in at.dataframe)

    at.session_state["admin_username"] = "admin1"
    at.session_state["admin_role"] = "admin"
    at.run()
    assert not at.exception
    assert "Custom rules editor" not in [tab.label for tab in at.tabs]
