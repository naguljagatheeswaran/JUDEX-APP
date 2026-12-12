"""Safety-focused regression checks for difficult complaint narratives."""

from judex.engine import JudexEngine
from judex.matcher import BNSMatcher


def test_spelling_mistakes_still_surface_a_theft_lead() -> None:
    match = BNSMatcher().rank("My phon was stollen from my bag at the market", limit=3)
    assert match
    assert any(item.section.number in {303, 304} for item in match)


def test_vague_complaint_is_not_forced_into_a_confident_answer() -> None:
    matcher = BNSMatcher()
    matches = matcher.rank("Something bad happened and I need help", limit=3)
    assert matches
    assert not matcher.is_confident(matches[0], matches[1])


def test_long_mixed_language_narrative_returns_ranked_leads() -> None:
    text = (
        "Kal ek unknown caller said he was from my bank. Usne OTP manga aur UPI se paise "
        "nikal gaye. I called back but he threatened me and said he would misuse my details. "
        "I have screenshots and the transaction reference."
    )
    analysis = JudexEngine(BNSMatcher()).analyse(text)
    assert analysis.section_matches
    assert analysis.classifier_probabilities


def test_multiple_allegations_are_presented_as_separate_review_leads() -> None:
    text = (
        "A fake bank officer created an account using my identity, took money through UPI, "
        "and threatened me with messages when I reported it."
    )
    analysis = JudexEngine(BNSMatcher()).analyse(text)
    assert len(analysis.related_allegations) >= 2
    assert len({item.category for item in analysis.related_allegations}) == len(analysis.related_allegations)


def test_sarcastic_or_misleading_language_does_not_crash() -> None:
    analysis = JudexEngine(BNSMatcher()).analyse(
        "Great, totally not a scam: a prince asked for my OTP and my money disappeared."
    )
    assert analysis.section_matches


def test_no_crime_or_self_defense_returns_no_bns_sections() -> None:
    analysis = JudexEngine(BNSMatcher()).analyse(
        "I pushed back an attacker in self-defense when he tried to hit me."
    )
    top_category = max(analysis.classifier_probabilities, key=analysis.classifier_probabilities.get)
    assert top_category == "No Crime / Self-Defense"
    assert analysis.section_matches == []
    assert analysis.related_allegations == ()
