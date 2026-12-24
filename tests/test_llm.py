"""Tests for the optional, grounded LLM explanation layer."""

from __future__ import annotations

import json

import pytest

import judex.llm as llm
from judex.catalogue import SECTION_BY_NUMBER
from judex.llm import LLMClient


CANDIDATES = (SECTION_BY_NUMBER[303], SECTION_BY_NUMBER[304], SECTION_BY_NUMBER[319])


def _client(**overrides) -> LLMClient:
    values = {
        "model": "test-model",
        "base_url": "http://localhost:11434/v1",
        "api_key": "",
        "timeout": 1.0,
    }
    values.update(overrides)
    return LLMClient(**values)


def _response(content) -> dict:
    if not isinstance(content, str):
        content = json.dumps(content)
    return {"choices": [{"message": {"content": content}}]}


def test_local_server_needs_no_key_but_remote_does() -> None:
    assert _client().available is True
    assert _client(base_url="https://api.example.com/v1").available is False
    assert _client(base_url="https://api.example.com/v1", api_key="secret").available is True
    assert _client(model="").available is False


def test_explain_redacts_pii_before_sending(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_post(url, payload, headers, timeout):
        captured["payload"] = payload
        captured["headers"] = headers
        return _response({"ranked": [{"section": 303, "reason": "Wallet was taken."}], "uncertain": False})

    monkeypatch.setattr(llm, "_post_json", fake_post)
    client = _client(api_key="k")
    result = client.explain(
        "Call 9876543210 or email thief@example.com, my Aadhaar is 1234 5678 9012 and my wallet was stolen.",
        CANDIDATES,
        "Theft",
    )

    assert result is not None
    assert result.ranked[0].section == 303
    sent = json.dumps(captured["payload"])
    assert "9876543210" not in sent
    assert "thief@example.com" not in sent
    assert "1234 5678 9012" not in sent
    assert "[PHONE]" in sent and "[EMAIL]" in sent and "[AADHAAR]" in sent
    assert captured["headers"]["Authorization"] == "Bearer k"
    # Candidate titles are provided as grounding context.
    assert "Section 319" in sent


def test_explain_discards_sections_outside_the_shortlist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        llm,
        "_post_json",
        lambda *a, **k: _response(
            {
                "ranked": [
                    {"section": 999, "reason": "invented"},
                    {"section": 304, "reason": "phone grabbed from hand"},
                    {"section": 304, "reason": "duplicate"},
                    {"section": "319", "reason": "fake bank officer"},
                ],
                "uncertain": False,
                "missing_facts": ["Was a weapon used?", "  ", "Was a weapon used?"],
            }
        ),
    )
    result = _client().explain("A stranger grabbed my phone and ran.", CANDIDATES)

    assert result is not None
    assert [item.section for item in result.ranked] == [304, 319]
    assert result.missing_facts == ("Was a weapon used?",)
    assert result.uncertain is False


def test_explain_parses_fenced_json(monkeypatch: pytest.MonkeyPatch) -> None:
    fenced = '```json\n{"ranked": [{"section": 303, "reason": "theft"}], "uncertain": false}\n```'
    monkeypatch.setattr(llm, "_post_json", lambda *a, **k: _response(fenced))
    result = _client().explain("My wallet was stolen.", CANDIDATES)
    assert result is not None
    assert result.ranked[0].section == 303


@pytest.mark.parametrize(
    "outcome",
    [
        "malformed",
        "wrong-shape",
        "network",
    ],
)
def test_explain_degrades_to_none(monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    if outcome == "malformed":
        monkeypatch.setattr(llm, "_post_json", lambda *a, **k: _response("not json at all"))
    elif outcome == "wrong-shape":
        monkeypatch.setattr(llm, "_post_json", lambda *a, **k: {"nope": True})
    else:
        def boom(*args, **kwargs):
            raise OSError("connection refused")

        monkeypatch.setattr(llm, "_post_json", boom)

    assert _client().explain("My wallet was stolen.", CANDIDATES) is None


def test_explain_returns_none_when_no_candidates() -> None:
    assert _client().explain("My wallet was stolen.", ()) is None
