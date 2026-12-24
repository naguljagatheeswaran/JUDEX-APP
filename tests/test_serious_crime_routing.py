"""Regression tests: serious allegations must never be silenced as "No Crime"."""

from judex.classifiers import NO_CRIME_CATEGORY
from judex.engine import JudexEngine
from judex.matcher import BNSMatcher
from judex.safety import has_serious_harm_signal


def _top_category(analysis) -> str:
    return max(analysis.classifier_probabilities, key=analysis.classifier_probabilities.get)


def _analyse(text: str):
    return JudexEngine(BNSMatcher()).analyse(text)


def test_child_sexual_abuse_is_not_classified_as_no_crime() -> None:
    analysis = _analyse("my daughter was molested")
    assert _top_category(analysis) != NO_CRIME_CATEGORY
    assert analysis.section_matches


def test_inappropriate_touching_is_not_classified_as_no_crime() -> None:
    analysis = _analyse("a man touched my daughter inappropriately")
    assert _top_category(analysis) != NO_CRIME_CATEGORY
    assert analysis.section_matches


def test_sexual_abuse_routes_to_a_sexual_offence_section_lead() -> None:
    analysis = _analyse("my daughter was molested by a neighbour")
    sections = {match.section.number for match in analysis.section_matches}
    assert sections & {63, 64, 65, 70, 74, 75, 76, 77, 78, 79}


def test_serious_harm_signal_detection() -> None:
    assert has_serious_harm_signal("my daughter was molested")
    assert has_serious_harm_signal("he raped her")
    assert has_serious_harm_signal("the child was abused")
    assert not has_serious_harm_signal("I pushed back an attacker in self-defense")


def test_weak_no_crime_guess_does_not_suppress_results(monkeypatch) -> None:
    engine = JudexEngine(BNSMatcher())

    def weak_no_crime(text: str) -> dict[str, float]:
        scores = {name: 0.01 for name in engine.topic_classifier._by_name}
        scores[NO_CRIME_CATEGORY] = 0.20  # argmax, but far below the 0.34 gate
        return scores

    monkeypatch.setattr(engine.topic_classifier, "probabilities", weak_no_crime)
    analysis = engine.analyse("my wallet was stolen")
    assert analysis.section_matches


def test_confident_no_crime_still_suppresses_plain_self_defense() -> None:
    analysis = _analyse("I pushed back an attacker in self-defense when he tried to hit me")
    assert _top_category(analysis) == NO_CRIME_CATEGORY
    assert analysis.section_matches == []
