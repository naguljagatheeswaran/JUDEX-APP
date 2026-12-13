"""Regression checks for the admin-only Note Wall and Review Queue game."""

from judex.catalogue import SECTIONS
from judex.feedback import AdminAuthRepository
from judex.matcher import BNSMatcher, Match, ScoringProfile


def _repository(tmp_path) -> AdminAuthRepository:
    repo = AdminAuthRepository(tmp_path / "judex_features.db")
    assert repo.ensure_admin("admin0", "password123", role="superadmin")
    assert repo.ensure_admin("admin1", "password123", role="admin")
    assert repo.ensure_admin("reviewer1", "password123", role="reviewer")
    return repo


def test_note_wall_reactions_pins_and_scoreboard(tmp_path) -> None:
    repo = _repository(tmp_path)
    assert repo.add_note("admin0", "Pin this evidence.")[0]
    note = repo.list_notes(limit=1)[0]
    note_id = int(note["id"])

    assert repo.set_note_pinned(note_id, "admin1", True)[0]
    assert int(repo.list_notes(limit=1)[0]["pinned"]) == 1

    assert repo.toggle_note_reaction(note_id, "admin1", "⚖️")[0]
    assert len(repo.note_reactions([note_id])) == 1
    assert repo.toggle_note_reaction(note_id, "admin1", "⚖️")[0]
    assert repo.note_reactions([note_id]) == []

    assert repo.record_game_result("admin1", True)[0]
    assert repo.record_game_result("admin1", False)[0]
    stats = repo.game_stats("admin1")
    assert stats is not None
    assert int(stats["played"]) == 2
    assert int(stats["correct"]) == 1
    assert int(stats["best_streak"]) == 1
    assert repo.game_leaderboard()[0]["username"] == "admin1"


def test_reviewers_cannot_pin_or_react(tmp_path) -> None:
    repo = _repository(tmp_path)
    repo.add_note("admin0", "Reviewer read only.")
    note_id = int(repo.list_notes(limit=1)[0]["id"])

    assert not repo.set_note_pinned(note_id, "reviewer1", True)[0]
    assert not repo.toggle_note_reaction(note_id, "reviewer1", "👀")[0]


def test_fun_feature_flags_default_on_and_persist(tmp_path) -> None:
    repo = _repository(tmp_path)
    assert all(repo.get_feature_flags().values())

    assert not repo.set_feature_flag("model_tarot", False, actor="admin1")[0]
    assert not repo.set_feature_flag("model_tarot", False)[0]
    assert repo.set_feature_flag("model_tarot", False, actor="admin0")[0]
    assert repo.set_feature_flag("mentalist", False, actor="admin0")[0]

    fresh = AdminAuthRepository(tmp_path / "judex_features.db")
    flags = fresh.get_feature_flags()
    assert flags["model_tarot"] is False
    assert flags["mentalist"] is False
    assert flags["bns_game"] is True

    assert not fresh.set_feature_flag("not_a_feature", True)[0]
    actions = [row["action"] for row in fresh.audit_logs(limit=10)]
    assert actions.count("feature_toggled") == 2


def test_scoring_profile_controls_confidence_gate() -> None:
    match = Match(
        section=SECTIONS[0],
        confidence=45,
        keyword_score=0.80,
        semantic_score=0.20,
        learned_score=0.0,
        classifier_score=0.0,
        matched_terms=("stole my phone",),
    )
    assert not BNSMatcher().is_confident(match, None)
    relaxed = BNSMatcher(profile=ScoringProfile(min_confidence=40))
    assert relaxed.is_confident(match, None)
