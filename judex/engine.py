"""Fused complaint-classification and BNS section analysis."""

from __future__ import annotations

from dataclasses import dataclass

from judex.classifiers import CLASSIFIERS, NO_CRIME_CATEGORY, TopicClassifier
from judex.matcher import BNSMatcher, Match
from judex.safety import has_serious_harm_signal


@dataclass(frozen=True)
class Analysis:
    classifier_probabilities: dict[str, float]
    section_matches: list[Match]
    related_allegations: tuple["RelatedAllegation", ...] = ()


@dataclass(frozen=True)
class RelatedAllegation:
    """A separately supported complaint topic in a single narrative.

    These are leads for review, not a conclusion that several offences apply.
    """

    category: str
    probability: float
    match: Match | None


class JudexEngine:
    """One pipeline: category classifier first, BNS ranking second."""

    def __init__(
        self,
        matcher: BNSMatcher,
        approved_classifier_examples: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.matcher = matcher
        self.topic_classifier = TopicClassifier(approved_classifier_examples)
        self.classifier_sections = {
            item.name: item.section_numbers for item in CLASSIFIERS
        }

    def analyse(self, text: str) -> Analysis:
        probabilities = self.topic_classifier.probabilities(text)
        ordered = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
        top_category = ordered[0][0] if ordered else ""
        top_probability = ordered[0][1] if ordered else 0.0
        # Only suppress BNS results when "No Crime" is an actual confident
        # verdict. A weak guess must never hide a real allegation, and serious
        # harm language always keeps the matcher in the loop.
        if (
            top_category == NO_CRIME_CATEGORY
            and top_probability >= 0.34
            and not has_serious_harm_signal(text)
        ):
            return Analysis(probabilities, [], ())

        prepared = self.matcher.prepare(text)
        if prepared is None:
            return Analysis(probabilities, [], ())
        matches = self.matcher.rank_prepared(
            prepared,
            classifier_probabilities=probabilities,
            classifier_sections=self.classifier_sections,
        )
        # A complaint can describe more than one allegation.  Keep only
        # independently plausible topics, and use each as a routing hint to
        # surface a separate section lead.  This avoids pretending there is
        # one definitive provision while keeping the result compact.
        related: list[RelatedAllegation] = []
        seen_sections: set[int] = set()
        for category, probability in ordered:
            if len(related) >= 3 or probability < max(0.12, top_probability * 0.42):
                break
            category_matches = self.matcher.rank_prepared(
                prepared,
                limit=3,
                classifier_probabilities={category: 1.0},
                classifier_sections=self.classifier_sections,
            )
            match = next((item for item in category_matches if item.section.number not in seen_sections), None)
            if match:
                seen_sections.add(match.section.number)
            related.append(RelatedAllegation(category, probability, match))
        return Analysis(probabilities, matches, tuple(related))
