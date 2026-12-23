"""Regression checks for the admin Note Wall and matcher confidence gates."""

from judex.catalogue import SECTIONS
from judex.feedback import AdminAuthRepository
from judex.matcher import BNSMatcher, Match, ScoringProfile


def _repository(tmp_path) -> AdminAuthRepository:
    repo = AdminAuthRepository(tmp_path / "judex_features.db")
    assert repo.ensure_admin("admin0", "password123", role="superadmin")
    assert repo.ensure_admin("admin1", "password123", role="admin")
    assert repo.ensure_admin("reviewer1", "password123", role="reviewer")
    return repo


def test_note_wall_post_and_delete(tmp_path) -> None:
    repo = _repository(tmp_path)
    assert repo.add_note("admin0", "Pin this evidence.")[0]
    note = repo.list_notes(limit=1)[0]
    note_id = int(note["id"])

    assert not repo.delete_note(note_id, "admin1")[0]
    assert repo.delete_note(note_id, "admin0")[0]
    assert repo.list_notes() == []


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
