"""Safety, PII redaction, contextual helplines, and written complaint draft helpers."""

from __future__ import annotations

import re
from typing import Iterable


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
_PHONE_RE = re.compile(r"(?:\+?91[\s-]?)?\b[6-9]\d{9}\b")
_ACCOUNT_RE = re.compile(r"\b\d{9,18}\b")
_OTP_RE = re.compile(r"(?i)\b(otp|pin|cvv)\s*(?:is|:|=)?\s*\d{4,8}\b")

_URGENT_TERMS = (
    "kill myself", "suicide", "self-harm", "self harm", "end my life",
    "bleeding", "unconscious", "weapon", "gun", "knife", "kidnap", "abduct",
    "right now", "trapped", "child", "minor", "schoolgirl", "schoolboy",
)

# Harm this serious must never be hidden by a weak "No Crime" classifier guess.
_SERIOUS_HARM_RE = re.compile(
    r"\b(?:rape|raped|molest(?:ed|ation)?|sexual(?:ly)?|abuse(?:d)?|pocso|"
    r"murder(?:ed)?|kill(?:ed)?|stab(?:bed)?|gun|weapon|kidnap(?:ped)?|"
    r"traffick(?:ed|ing)?|suicide|self-harm|dowry)\b",
    re.IGNORECASE,
)


def has_serious_harm_signal(text: str) -> bool:
    """True when a narrative mentions harm serious enough to never suppress results."""
    return bool(_SERIOUS_HARM_RE.search(text))


def redact_pii(text: str) -> str:
    """Mask emails, Aadhaar-like numbers, phone numbers, account numbers, and OTPs."""
    redacted = _EMAIL_RE.sub("[EMAIL]", text)
    redacted = _OTP_RE.sub(lambda m: f"{m.group(1).upper()} [REDACTED]", redacted)
    redacted = _AADHAAR_RE.sub("[AADHAAR]", redacted)
    redacted = _PHONE_RE.sub("[PHONE]", redacted)
    redacted = _ACCOUNT_RE.sub("[ACCOUNT]", redacted)
    return redacted


def detect_safety_helplines(text: str, top_category: str = "") -> tuple[bool, list[tuple[str, str]]]:
    """Return (is_urgent, [(label, detail), ...]) based on narrative and category."""
    lower = text.lower()
    cat_lower = top_category.lower()
    is_urgent = any(term in lower for term in _URGENT_TERMS)

    helplines: list[tuple[str, str]] = [("Emergency (Police / Medical)", "Call 112")]
    if any(k in lower or k in cat_lower for k in ("upi", "otp", "bank", "cyber", "online", "phish", "fraud", "scam", "cheat")):
        helplines.append(("Cyber Crime Helpline", "Call 1930 or report at cybercrime.gov.in"))
    if any(k in lower or k in cat_lower for k in ("woman", "wife", "husband", "domestic", "dowry", "stalk", "modesty", "harass", "sexual", "molest", "rape", "abuse")):
        helplines.append(("Women Helpline", "Call 181 or 1091"))
    if any(k in lower for k in ("child", "minor", "boy", "girl", "school", "daughter", "son")):
        helplines.append(("Childline India", "Call 1098"))
    helplines.append(("Free Legal Aid (NALSA)", "Call 15100"))
    return is_urgent, helplines


def build_complaint_draft(narrative: str, top_category: str, matches: Iterable[object]) -> str:
    """Build a ready-to-edit Markdown written complaint draft and evidence checklist."""
    match_lines = []
    for m in matches:
        sec = getattr(m, "section", None)
        if sec is not None:
            match_lines.append(f"- **BNS Section {sec.number}** — {sec.title}")
    sections_block = "\n".join(match_lines) if match_lines else "- *(No specific BNS section identified — consult a legal professional)*"

    lower = narrative.lower()
    evidence = [
        "- [ ] Government-issued ID proof (Aadhaar / Voter ID / Passport)",
        "- [ ] Written timeline of events (dates, times, locations, names)",
    ]
    if any(k in lower for k in ("upi", "bank", "otp", "transfer", "money", "account", "payment")):
        evidence.extend([
            "- [ ] Bank statement / passbook showing the disputed transaction(s)",
            "- [ ] UPI / transaction reference IDs and payment screenshots",
            "- [ ] Bank dispute / chargeback reference number",
        ])
    if any(k in lower for k in ("call", "message", "whatsapp", "sms", "threat", "email", "online", "video")):
        evidence.extend([
            "- [ ] Screenshots of chats, emails, profiles, or call logs (with visible numbers/timestamps)",
            "- [ ] Original device / unedited media preserved for forensic verification",
        ])
    if any(k in lower for k in ("hit", "hurt", "injury", "assault", "hospital", "blood", "fracture")):
        evidence.append("- [ ] Medico-Legal Certificate (MLC) / hospital treatment records & photos of injuries")
    if any(k in lower for k in ("stolen", "theft", "phone", "laptop", "vehicle", "bike")):
        evidence.append("- [ ] Purchase invoice / IMEI number / vehicle registration (RC)")

    evidence_block = "\n".join(evidence)
    return f"""# Written Complaint Draft (For Review)

**To,**
The Station House Officer (SHO),
[Police Station Name],
[City / District]

**Date:** [DD/MM/YYYY]

**Subject:** Complaint regarding {top_category or "incident"}

**Respected Sir/Madam,**

I, **[Your Full Name]**, residing at **[Your Full Address]** (Contact: **[Your Phone Number]**), wish to report the following incident that occurred on **[Date & Time]** at **[Place of Incident]**:

> {narrative.strip()}

### Possible BNS Provisions for Reference (Not Legal Advice)
{sections_block}

### Request
I request you to kindly take cognizance of the above facts, register an appropriate complaint/FIR, and take necessary action under the Bharatiya Nyaya Sanhita (BNS), 2023.

Yours faithfully,
**[Your Signature]**
**[Your Full Name]**

---

### Evidence & Documents Checklist
{evidence_block}
"""
