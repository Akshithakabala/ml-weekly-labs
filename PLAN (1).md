# Plan
- **Input:** scikit-learn `load_wine` (178 rows, 13 numeric features, 3 classes).
- **Output:** candidate CV scores, selected tree, test confusion matrix, per-class scores, macro F1, test report.
- **Order:** split -> depth experiment -> depth/leaf grid -> one test evaluation -> metric checks.
- **Dependencies:** numpy, pandas, scikit-learn.
- **Method:** decision tree, because its rules are readable and depth directly controls complexity.
