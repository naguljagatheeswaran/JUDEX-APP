"""Reproducible, prototype-only evaluation reports for Judex."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from judex.classifiers import TopicClassifier
from judex.matcher import BNSMatcher


@dataclass(frozen=True)
class SectionEvaluation:
    total: int
    top_1_accuracy: float
    top_3_accuracy: float
    precision: float
    recall: float
    uncertain_rate: float
    uncertain_correct_rate: float


def evaluate_sections(path: str | Path) -> SectionEvaluation:
    """Measure section ranking on a labelled, held-out CSV."""
    with open(path, encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    matcher = BNSMatcher()
    actual: list[int] = []
    predicted: list[int] = []
    top_3_hits = uncertain = uncertain_hits = 0
    for row in rows:
        expected = int(row["section"])
        ranked = matcher.rank(row["complaint"], limit=3)
        if not ranked:
            continue
        top = ranked[0]
        actual.append(expected)
        predicted.append(top.section.number)
        top_3_hits += int(expected in {item.section.number for item in ranked})
        is_uncertain = not matcher.is_confident(top, ranked[1] if len(ranked) > 1 else None)
        uncertain += int(is_uncertain)
        uncertain_hits += int(is_uncertain and expected == top.section.number)
    total = len(actual)
    precision, recall, _, _ = precision_recall_fscore_support(
        actual, predicted, average="micro", zero_division=0
    ) if total else (0.0, 0.0, 0.0, None)
    return SectionEvaluation(
        total, sum(a == p for a, p in zip(actual, predicted)) / total if total else 0.0,
        top_3_hits / total if total else 0.0, float(precision), float(recall),
        uncertain / total if total else 0.0,
        uncertain_hits / uncertain if uncertain else 0.0,
    )


def evaluate_categories(path: str | Path) -> tuple[dict[str, float], pd.DataFrame]:
    """Return macro metrics and a readable category confusion matrix."""
    data = pd.read_csv(path)
    classifier = TopicClassifier()
    actual = data["category"].tolist()
    predicted = [classifier.predict(text)["category"] or "Uncertain" for text in data["complaint"]]
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="macro", zero_division=0
    )
    matrix = pd.crosstab(pd.Series(actual, name="Actual"), pd.Series(predicted, name="Predicted"))
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}, matrix


# Compatibility for existing callers.
def evaluate(path: str | Path) -> tuple[int, int, float]:
    report = evaluate_sections(path)
    return round(report.top_1_accuracy * report.total), report.total, report.top_1_accuracy


if __name__ == "__main__":
    report = evaluate_sections(Path(__file__).parent.parent / "tests" / "data" / "evaluation_cases.csv")
    print(f"Top-1: {report.top_1_accuracy:.1%} | Top-3: {report.top_3_accuracy:.1%} | Precision: {report.precision:.1%} | Recall: {report.recall:.1%}")
