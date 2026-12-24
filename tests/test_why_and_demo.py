"""Regression checks for the Why-this-section breakdown."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def _app(tmp_path: Path, monkeypatch) -> AppTest:
    monkeypatch.setenv("JUDEX_DB_PATH", str(tmp_path / "why_demo.db"))
    at = AppTest.from_file("app.py", default_timeout=90)
    at.run()
    assert not at.exception
    return at


def _analyse(at: AppTest) -> None:
    next(
        button for button in at.button if button.label.startswith("Analyse complaint")
    ).click().run()
    assert not at.exception


def test_why_breakdown_shows_signals_and_highlights(
    tmp_path: Path, monkeypatch
) -> None:
    at = _app(tmp_path, monkeypatch)
    at.text_area(key="analyser_input_widget").set_value(
        "Someone stole my mobile phone from my bag at the market."
    )
    _analyse(at)

    expander_labels = [item.label for item in at.expander]
    assert any("Why this section?" in label for label in expander_labels)
    page_markdown = " ".join(block.value for block in at.markdown)
    for signal in (
        "Rule / Keyword Score",
        "Semantic Similarity",
        "Learned Feedback Score",
        "Stage-1 Classifier Signal",
    ):
        assert signal in page_markdown
    assert "term-pill" in page_markdown
    assert "<mark>" in page_markdown
    assert "Weighted signals:" in page_markdown

    comparison = next(
        frame.value
        for frame in at.dataframe
        if {"Rule", "Semantic", "Learned", "Classifier"}.issubset(frame.value.columns)
    )
    assert len(comparison) >= 2
