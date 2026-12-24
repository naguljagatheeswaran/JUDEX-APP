"""Diagnostic accuracy on messy, real-world phrasing (Hinglish, slang, euphemisms).

The labels are project-authored expectations, not legal ground truth. The
floor guards against regressions; it is intentionally below the measured
baseline because the underlying data is still curated/synthetic.
"""

from __future__ import annotations

import csv
from pathlib import Path

from judex.classifiers import TopicClassifier

CASES = Path(__file__).with_name("data") / "real_world_cases.csv"


def test_real_world_phrasing_stays_above_floor() -> None:
    classifier = TopicClassifier()
    with CASES.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    failures: list[str] = []
    for row in rows:
        probabilities = classifier.probabilities(row["complaint"])
        predicted = max(probabilities, key=probabilities.get)
        if predicted != row["category"]:
            failures.append(
                f"{row['complaint']!r}: expected {row['category']}, got {predicted}"
            )
    accuracy = (len(rows) - len(failures)) / len(rows)
    assert accuracy >= 0.85, (
        f"real-world accuracy {accuracy:.0%} below floor; failures: {failures}"
    )
