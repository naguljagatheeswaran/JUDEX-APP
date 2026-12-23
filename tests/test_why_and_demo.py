"""Regression checks for the Why-this-section breakdown and viva demo presets."""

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


def test_demo_presets_load_edge_cases(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch)
    assert {button.key for button in at.button} >= {"demo_0", "demo_1", "demo_2", "demo_3"}

    expected = {
        "demo_0": "A fake bank officer",
        "demo_1": "Someone stole my laptp",
        "demo_2": "Outside the metro station",
        "demo_3": "Someone did something bad",
    }
    for key, prefix in expected.items():
        at.button(key=key).click().run()
        assert not at.exception
        assert at.text_area(key="analyser_input_widget").value.startswith(prefix)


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


def test_multi_allegation_demo_surfaces_related_leads(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch)
    at.button(key="demo_0").click().run()
    _analyse(at)
    assert "Possible connected allegations" in " ".join(
        block.value for block in at.markdown
    )


def test_self_defense_demo_reports_no_crime(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch)
    at.button(key="demo_2").click().run()
    _analyse(at)
    notices = " ".join(item.value for item in at.info)
    assert "No BNS offence identified" in notices or "could not confidently identify" in notices
