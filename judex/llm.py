"""Optional, grounded LLM helper for explaining and re-ranking BNS shortlists.

This module is deliberately defensive:

* The narrative is PII-redacted before it leaves the process.
* The model only ever sees the candidate sections chosen by the existing
  deterministic matcher, and any section number it returns outside that
  shortlist is discarded.
* Every network/parsing failure degrades to ``None`` so the core Judex engine
  keeps working without an LLM.

It speaks the OpenAI-compatible ``/chat/completions`` protocol, which covers
hosted providers (OpenAI, Groq, Gemini's compatibility endpoint, ...) and a
local Ollama server (``http://localhost:11434/v1``) with no extra dependency.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable
from urllib import error, request
from urllib.parse import urlparse

from .bns_details import get_bns_procedural_info
from .catalogue import BNSSection
from .safety import redact_pii

_MAX_REASON_CHARS = 280
_MAX_MISSING_FACT_CHARS = 160
_MAX_MISSING_FACTS = 4

_SYSTEM_PROMPT = (
    "You are Judex's legal triage assistant for Indian complaints under the "
    "Bharatiya Nyaya Sanhita (BNS), 2023. You are not a lawyer and you do not give "
    "legal advice. You MUST rank only the candidate BNS sections supplied in the "
    "user message. Never invent or mention any other section number. If the facts "
    "are too vague to choose, say so with uncertain=true. Reply with strict JSON "
    "only, no markdown, using this shape: "
    '{"ranked": [{"section": <int>, "reason": "<one short sentence>"}], '
    '"uncertain": <true|false>, "missing_facts": ["<detail that would help>"]}'
)


@dataclass(frozen=True)
class RankedSuggestion:
    """One candidate section re-ranked by the LLM with a short reason."""

    section: int
    reason: str


@dataclass(frozen=True)
class LLMExplanation:
    """Validated LLM output, already filtered to the candidate shortlist."""

    ranked: tuple[RankedSuggestion, ...]
    uncertain: bool
    missing_facts: tuple[str, ...]
    model: str


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    """POST JSON with the stdlib and return the decoded response.

    Kept as a module-level function so tests can monkeypatch it without a
    network connection.
    """
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=body, headers=headers, method="POST")
    with request.urlopen(req, timeout=timeout) as response:  # noqa: S310 - fixed http(s) config
        return json.loads(response.read().decode("utf-8"))


def _strip_code_fence(content: str) -> str:
    text = content.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return fence.group(1) if fence else text


def _clean_line(value: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit]


class LLMClient:
    """Minimal OpenAI-compatible client with strict output validation."""

    def __init__(
        self,
        model: str = "",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "",
        timeout: float = 30.0,
    ) -> None:
        self.model = (model or "").strip()
        self.base_url = (base_url or "").strip().rstrip("/")
        self.api_key = (api_key or "").strip()
        self.timeout = timeout

    def _is_local(self) -> bool:
        host = (urlparse(self.base_url).hostname or "").lower()
        return host in {"localhost", "127.0.0.1", "::1"}

    @property
    def available(self) -> bool:
        """True when a model is configured and either a key or a local server is used."""
        if not self.model or not self.base_url:
            return False
        return bool(self.api_key) or self._is_local()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _candidate_block(candidates: Iterable[BNSSection]) -> str:
        lines: list[str] = []
        for section in candidates:
            info = get_bns_procedural_info(section)
            lines.append(
                f"- Section {section.number}: {section.title} "
                f"(category: {section.category}; punishment: {info.punishment})"
            )
        return "\n".join(lines)

    def explain(
        self,
        narrative: str,
        candidates: Iterable[BNSSection],
        top_category: str = "",
    ) -> LLMExplanation | None:
        """Ask the configured model to explain/re-rank a shortlist.

        Returns ``None`` when the client is unavailable or anything goes wrong,
        so callers can always fall back to the deterministic Judex output.
        """
        if not self.available:
            return None
        candidate_list = list(candidates)
        if not candidate_list:
            return None
        allowed = {section.number for section in candidate_list}

        safe_narrative = redact_pii(narrative.strip())
        if not safe_narrative:
            return None
        user_prompt = (
            f"Complaint category from the first-stage classifier: {top_category or 'unknown'}\n\n"
            f"Complaint narrative (identifiers already redacted):\n{safe_narrative}\n\n"
            f"Candidate BNS sections (rank ONLY these):\n{self._candidate_block(candidate_list)}\n\n"
            "Rank the candidates that the facts actually support, best first. "
            "Give one short reason per section, quote only facts present in the narrative, "
            "set uncertain=true if the narrative is too vague, and list missing facts that "
            "would change the result."
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 500,
            "stream": False,
        }

        try:
            response = _post_json(
                f"{self.base_url}/chat/completions",
                payload,
                self._headers(),
                self.timeout,
            )
            content = response["choices"][0]["message"]["content"]
            parsed = json.loads(_strip_code_fence(str(content)))
        except (KeyError, IndexError, TypeError, ValueError, OSError, error.URLError, TimeoutError):
            return None

        if not isinstance(parsed, dict):
            return None

        ranked: list[RankedSuggestion] = []
        seen: set[int] = set()
        raw_ranked = parsed.get("ranked")
        for item in raw_ranked if isinstance(raw_ranked, list) else []:
            if not isinstance(item, dict):
                continue
            try:
                number = int(item.get("section"))
            except (TypeError, ValueError):
                continue
            if number not in allowed or number in seen:
                continue
            seen.add(number)
            ranked.append(RankedSuggestion(number, _clean_line(item.get("reason"), _MAX_REASON_CHARS)))

        raw_missing = parsed.get("missing_facts")
        missing = tuple(
            dict.fromkeys(
                _clean_line(value, _MAX_MISSING_FACT_CHARS)
                for value in (raw_missing if isinstance(raw_missing, list) else [])
                if _clean_line(value, _MAX_MISSING_FACT_CHARS)
            )
        )[:_MAX_MISSING_FACTS]

        uncertain = bool(parsed.get("uncertain")) or not ranked
        return LLMExplanation(ranked=tuple(ranked), uncertain=uncertain, missing_facts=missing, model=self.model)
