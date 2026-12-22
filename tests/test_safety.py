"""Tests for PII redaction, contextual safety helplines, and written complaint drafts."""

from __future__ import annotations

from judex.catalogue import SECTION_BY_NUMBER
from judex.matcher import Match
from judex.safety import build_complaint_draft, detect_safety_helplines, redact_pii


def test_redact_pii_masks_sensitive_identifiers() -> None:
    raw = (
        "Call me at 9876543210 or email user@example.com. "
        "My Aadhaar is 1234 5678 9012, account 12345678901234, and OTP: 482910."
    )
    cleaned = redact_pii(raw)
    assert "9876543210" not in cleaned
    assert "user@example.com" not in cleaned
    assert "1234 5678 9012" not in cleaned
    assert "12345678901234" not in cleaned
    assert "482910" not in cleaned
    assert "[PHONE]" in cleaned
    assert "[EMAIL]" in cleaned
    assert "[AADHAAR]" in cleaned
    assert "[ACCOUNT]" in cleaned
    assert "OTP [REDACTED]" in cleaned


def test_detect_safety_helplines_flags_urgent_and_cyber_fraud() -> None:
    urgent, helplines = detect_safety_helplines(
        "A caller took money via UPI and threatened a minor with a knife right now.",
        "Cheating",
    )
    assert urgent is True
    joined = " ".join(f"{k} {v}" for k, v in helplines)
    assert "112" in joined
    assert "1930" in joined
    assert "1098" in joined
    assert "15100" in joined


def test_build_complaint_draft_includes_sections_and_checklist() -> None:
    section = SECTION_BY_NUMBER[318]
    match = Match(
        section=section,
        confidence=85,
        keyword_score=0.5,
        semantic_score=0.5,
        learned_score=0.0,
        classifier_score=0.5,
        matched_terms=("upi", "otp"),
    )
    draft = build_complaint_draft(
        "Someone asked for my OTP and transferred money via UPI.",
        "Cheating",
        [match],
    )
    assert "BNS Section 318" in draft
    assert "Written Complaint Draft" in draft
    assert "UPI / transaction reference IDs" in draft
    assert "[Your Full Name]" in draft
