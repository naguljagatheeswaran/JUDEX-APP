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

## Admin hierarchy and Control Room

The Control Room is a protected workspace separated from the public complaint analyser.

| Account | Name | Authority |
| --- | --- | --- |
| `admin0` | J Nagul | Superadmin — highest authority |
| `admin1` | Navneet Padmaraj | Admin |
| `admin2` | Akash Jain | Admin |
| `admin3` | Kabir Gupta | Admin |

- **Overview** — review workload, 14-day feedback trend, user verdicts, approved training signals, and an admin-only Model Tarot draw for morale. Team Chat is docked to the right edge on desktop and falls back into the page flow on narrow screens.
- **Review Queue** — search feedback, bulk approve/reject, correct labels before approving, and an admin-only “Guess the BNS Section” trainer with a persistent scoreboard.
- **Reviewed History** — search, re-review, and download a filtered CSV.
- **Notes** — the Note Wall: everyone signed in can post and read; administrators can add emoji reactions and pin evidence to the red-string board; only the author or `admin0` can delete a note.
- **Model Evaluation** — held-out prototype metrics.
- **Team & Security** — password change, account directory, account creation, and filterable audit log.
- **Superadmin Console (`admin0` only)** — named leadership directory, role changes, password resets, a What-if Lab for sandboxing scoring weights and confidence gates on the 23 held-out cases, fun-feature toggles for Model Tarot, the BNS guessing game, Note Wall extras, rubber-stamp actions, and the Mentalist, full feedback/audit exports, and rejected-feedback purge.

Authority is enforced in the data layer: `reviewer < admin < superadmin`. Only `admin0` can be a superadmin, cannot be disabled or demoted, and is the only account allowed to change roles, reset other passwords, export all data, or purge records. Legacy accounts are migrated to this hierarchy once at startup without overwriting later deliberate role changes.

The What-if Lab is ephemeral: it builds a temporary matcher with the chosen weights and confidence gates, reports the result, and never changes the production defaults, the live cached engine, or stored feedback.

Use environment variables or `.streamlit/secrets.toml` to configure the four account passwords (`JUDEX_ADMIN_*`, `JUDEX_SECOND_ADMIN_*`, `JUDEX_THIRD_ADMIN_*`, `JUDEX_FOURTH_ADMIN_*`).

## Testing

Run:

```bash
pytest -q
```

The complete BNS catalogue-coverage test and complaint-classifier held-out test now run on every normal pytest invocation; they are no longer marked as optional `slow` tests.

The test suite checks dataset splits, coverage of all 358 BNS sections and 24 complaint categories, training/test disjointness, the complaint-classifier held-out set, and the core matcher regression cases.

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
