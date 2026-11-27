# Judex v14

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
