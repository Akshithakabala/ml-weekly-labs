# Week 04: Evaluate a Shallow Decision Tree

## Purpose
Compare tree depths on the wine data, pick a small tree using development folds only, and evaluate it once on a held-out test set.

## Limitations
- Only 178 rows; the test set has 45, so one error changes accuracy by about 2.2 points.
- Results come from one split (seed 42). Another seed may give different numbers or a different tree.
- Depth 3 (leaf 1) scored 0.913 against 0.912 for larger leaf sizes. That difference is too small to mean much, and leaf 5 had a lower spread across folds.
- The data is a clean built-in set, so performance on real new samples is unknown.

## Setup and run
Tested with Python 3.12.3.

    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python tree_experiment.py

A successful run prints the tables below, ends with a test report (9 cases), and writes CSV files to `outputs/`. To save the console log: `python tree_experiment.py > outputs/run_output.txt`.

## Data provenance
Built-in scikit-learn `load_wine` dataset. The 4-value regression example is self-created.

## Method
- Stratified split: 133 development / 45 test, seed 42.
- 5-fold stratified cross-validation, metric macro F1.
- No scaling: tree splits do not depend on feature scale.
- Grid: max_depth 1, 3, 5; min_samples_leaf 5, 3, 1.

## Depth experiment
| max_depth | train F1 | CV F1 | gap |
|---|---|---|---|
| 1 | 0.526 | 0.502 | 0.024 |
| 3 | 0.998 | 0.913 | 0.085 |
| 5 | 1.000 | 0.905 | 0.095 |
| unrestricted | 1.000 | 0.905 | 0.095 |

Depth 1 underfits: one split gives two leaves, so it cannot predict three classes. Depths 5 and unrestricted reach perfect training scores but do not validate better than depth 3.

## Final result (max_depth=3, min_samples_leaf=1)
| true \ predicted | class_0 | class_1 | class_2 |
|---|---|---|---|
| class_0 | 14 | 1 | 0 |
| class_1 | 0 | 18 | 0 |
| class_2 | 0 | 1 | 11 |

Macro F1: **0.956**. Per-class scores are in `outputs/run_output.txt`.

## One class error
Test row 28 is class_0 but was predicted class_1. Its color_intensity (3.7) is just below the 3.82 threshold, so it went to the left branch. There ash = 2.1 and od280/od315 = 2.69 led to the class_1 leaf. Its proline is high (1020), but that branch never checks proline.

## Manual checks
- class_1 precision = 18 / (18 + 1 + 1) = 0.900
- class_1 recall = 18 / 18 = 1.000
- MAE: actual [10, 12, 15, 20], predicted [11, 11, 18, 19] gives (1 + 1 + 3 + 1) / 4 = 1.5

## Why the test set is not for tuning
If depth were chosen by test score, the test set would influence the model and the reported score would be too optimistic. All choices here use development folds.

## Files
- `PLAN.md`: plan
- `tree_experiment.py`: source code
- `requirements.txt`: dependencies
- `outputs/`: run log, depth and grid results, confusion matrix, test report
