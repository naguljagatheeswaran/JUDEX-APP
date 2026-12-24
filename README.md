# Judex v15

Judex is a classification/helper prototype for routing plain-language complaints to likely BNS sections. It is not a substitute for a lawyer and does not provide a definitive legal determination.

## What is included

- Existing Judex royal UI and background retained.
- Complaint classifier: 24 categories.
- BNS catalogue: all 358 sections.
- BNS training dataset: 28,640 examples (80%).
- BNS held-out test dataset: 7,160 examples (20%).
- Complaint-classifier training dataset: 2,880 examples (80%).
- Complaint-classifier held-out test dataset: 720 examples (20%).
- Every BNS section has 80 training and 20 held-out examples.
- Every complaint category has 120 training and 30 held-out examples.

## Public complaint analyser

- **One-click samples & guided intake** — sample-complaint chips under the text box, plus a guided question flow that builds the complaint for you.
- **Two-stage routing** — a complaint category (24) plus a shortlist of likely BNS sections with confidence, surfacing up to three separately supported leads for review.
- **"Why this section?" breakdown** — every suggestion exposes its weighted signals (rule/keyword score, semantic similarity, learned feedback score, stage-1 classifier signal) with the matching terms highlighted in the narrative.
- **No Crime / Self-Defense classifier** — lawful self-defence or non-criminal narratives suppress BNS sections, while serious-harm language can never be silenced by a weak "No Crime" guess.
- **Written complaint draft** — a downloadable Markdown complaint draft and evidence checklist, with PII redaction and contextual helplines and safety guidance.
- **Reference tools** — quick BNS section lookup, plain-language details for each matched section, a lawyer recommender by complaint category, session history, and a low-confidence filter.
- **Navigation** — a click-to-open left drawer with anchors to every section of the page.

## Admin hierarchy and Control Room

The Control Room is a protected workspace separated from the public complaint analyser.

| Account | Name | Authority |
| --- | --- | --- |
| `admin0` | J Nagul | Superadmin — highest authority |
| `admin1` | Navneet Padmaraj | Admin |
| `admin2` | Akash Jain | Admin |
| `admin3` | Kabir Gupta | Admin |

- **Overview** — review workload, 14-day feedback trend, user verdicts, and approved training signals.
- **Review Queue** — search feedback, bulk approve/reject, correct labels before approving, scenario escalation guidance, and a low-confidence / disagreed-only filter.
- **Reviewed History** — search, re-review, and download a filtered CSV.
- **Notes** — shared Note Wall: everyone signed in can post and read; only the author or `admin0` can delete a note.
- **Model Evaluation** — held-out prototype metrics.
- **Team & Security** — password change, account directory, account creation, and filterable audit log.
- **Superadmin Console (`admin0` only)** — named leadership directory, role changes, password resets, a What-if Lab for sandboxing scoring weights and confidence gates on the 23 held-out cases, a Code & Example Studio (read-only source viewer, live approved-example authoring, raw-signal test runner, and a live Custom Rules Editor that rebuilds the engine), full feedback/audit exports, and rejected-feedback purge.

Authority is enforced in the data layer: `reviewer < admin < superadmin`. Only `admin0` can be a superadmin, cannot be disabled or demoted, and is the only account allowed to change roles, reset other passwords, export all data, or purge records. Legacy accounts are migrated to this hierarchy once at startup without overwriting later deliberate role changes.

A fixed left rail switches between Control Room sections on desktop; native tabs remain for narrow screens and keyboard navigation.

The What-if Lab is ephemeral: it builds a temporary matcher with the chosen weights and confidence gates, reports the result, and never changes the production defaults, the live cached engine, or stored feedback.

Use environment variables or `.streamlit/secrets.toml` to configure the four account passwords (`JUDEX_ADMIN_*`, `JUDEX_SECOND_ADMIN_*`, `JUDEX_THIRD_ADMIN_*`, `JUDEX_FOURTH_ADMIN_*`).

## Optional AI explanation (LLM)

The core Judex engine is fully offline and needs no LLM. An optional explainer can be enabled on top of it; when it is not configured, the UI is unchanged.

Configure any OpenAI-compatible endpoint through environment variables or `.streamlit/secrets.toml`:

| Variable | Meaning |
| --- | --- |
| `JUDEX_LLM_MODEL` | Model name. Setting this enables the feature. |
| `JUDEX_LLM_BASE_URL` | API base URL (default `http://localhost:11434/v1`, i.e. local Ollama). |
| `JUDEX_LLM_API_KEY` | API key. Optional for a local server; required for hosted providers. |

Examples:

- Local Ollama: `JUDEX_LLM_MODEL=llama3.2` (Ollama must be running).
- Hosted OpenAI-compatible: `JUDEX_LLM_MODEL=<model>`, `JUDEX_LLM_BASE_URL=https://api.openai.com/v1`, `JUDEX_LLM_API_KEY=<key>`.

Safeguards in `judex/llm.py`: the complaint is PII-redacted before transmission, the user must tick a consent box, the model only receives the top candidate sections produced by the deterministic matcher, any section number outside that shortlist is discarded, and network/parsing failures silently fall back to the normal results. The explanation is clearly labelled as possibly wrong and not legal advice.

## Testing

Run:

```bash
pytest -q
```

The complete BNS catalogue-coverage test and complaint-classifier held-out test now run on every normal pytest invocation; they are no longer marked as optional `slow` tests.

The test suite checks dataset splits, coverage of all 358 BNS sections and 24 complaint categories, training/test disjointness, the complaint-classifier held-out set, and the core matcher regression cases.

A separate real-world stress set (`tests/data/real_world_cases.csv`) covers messy phrasing, Hinglish and euphemisms, with a regression floor in `tests/test_real_world_stress.py`. Hinglish is normalised to English before vectorising (`normalise_complaint` in `judex/classifiers.py`) and serious-harm language can never be silenced by a weak "No Crime" guess (`judex/engine.py`).

## Data caution

The expanded datasets are curated/synthetic development data intended for prototype evaluation. Passing these tests must not be interpreted as production or real-world legal accuracy.

## Product safeguards and evaluation

- Results use **evidence strength**, not a claim that a provision legally applies.
- Ambiguous narratives are shown as uncertain rather than forced into a result.
- A single narrative can surface up to three separately supported complaint leads for review.
- The admin-only evaluation dashboard reports section top-1 and top-3 accuracy, precision, recall, uncertainty behaviour, category macro precision/recall/F1, and a category confusion matrix.
- The evaluation is reproducible but remains limited to the bundled curated/synthetic held-out data. It is not a claim of field accuracy, legal validity, or safety for real cases.

## Privacy

Do not enter passwords, OTPs, complete financial account numbers, Aadhaar numbers, or other unnecessary personal identifiers. Feedback is stored locally in `data/judex_feedback.db` until an administrator reviews it.
