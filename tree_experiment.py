"""Week 04: evaluate a shallow decision tree on load_wine."""
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_wine
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.tree import DecisionTreeClassifier, export_text

SEED = 42
OUT = Path(__file__).parent / "outputs"


def main():
    OUT.mkdir(exist_ok=True)
    data = load_wine()
    X, y, names = data.data, data.target, list(data.target_names)

    # The test set is set aside here and used only once, at the end.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print(f"scikit-learn {sklearn.__version__}, seed {SEED}")
    print(f"Development rows: {len(y_dev)}, test rows: {len(y_test)}")

    # 1. Controlled experiment: only max_depth changes.
    rows = []
    for depth in [1, 3, 5, None]:
        s = cross_validate(
            DecisionTreeClassifier(max_depth=depth, random_state=SEED),
            X_dev, y_dev, cv=cv, scoring="f1_macro", return_train_score=True)
        tr, va = s["train_score"].mean(), s["test_score"].mean()
        rows.append({"max_depth": str(depth or "unrestricted"), "train_f1": tr,
                     "cv_f1": va, "cv_std": s["test_score"].std(), "gap": tr - va})
    depth_table = pd.DataFrame(rows).round(3)
    depth_table.to_csv(OUT / "depth_experiment.csv", index=False)
    print("\nDepth experiment (development folds)\n", depth_table.to_string(index=False))

    # 2. Small depth/leaf grid. Ties go to the first entry (the simpler tree).
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [1, 3, 5], "min_samples_leaf": [5, 3, 1]},
        cv=cv, scoring="f1_macro", return_train_score=True)
    grid.fit(X_dev, y_dev)
    res = pd.DataFrame(grid.cv_results_)[
        ["param_max_depth", "param_min_samples_leaf",
         "mean_train_score", "mean_test_score", "std_test_score"]].round(3)
    res.to_csv(OUT / "grid_results.csv", index=False)
    print("\nGrid results\n", res.to_string(index=False))
    model = grid.best_estimator_
    print("\nSelected:", grid.best_params_)
    print(export_text(model, feature_names=data.feature_names))

    # 3. Single held-out test evaluation.
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
    cm_df = pd.DataFrame(cm, index=[f"true_{n}" for n in names],
                         columns=[f"pred_{n}" for n in names])
    cm_df.to_csv(OUT / "confusion_matrix.csv")
    macro = f1_score(y_test, pred, average="macro")
    print("Confusion matrix\n", cm_df.to_string())
    print("\n" + classification_report(y_test, pred, target_names=names, digits=3))
    print(f"Test macro F1: {macro:.3f}")

    print("\nMisclassified test rows")
    wrong = np.where(pred != y_test)[0]
    for i in wrong:
        used = {data.feature_names[f]: float(X_test[i, f])
                for f in model.tree_.feature if f >= 0}
        print(f"test row {i}: true {names[y_test[i]]}, predicted {names[pred[i]]}, {used}")

    # 4. Manual precision/recall for class_1.
    tp = cm[1, 1]
    precision, recall = tp / cm[:, 1].sum(), tp / cm[1, :].sum()
    print(f"\nclass_1 by hand: precision {tp}/{cm[:, 1].sum()}={precision:.3f}, "
          f"recall {tp}/{cm[1, :].sum()}={recall:.3f}")

    # 5. Separate small regression example (self-created numbers).
    actual = np.array([10.0, 12.0, 15.0, 20.0])
    guess = np.array([11.0, 11.0, 18.0, 19.0])
    mae = mean_absolute_error(actual, guess)  # (1+1+3+1)/4 = 1.5
    rmse = np.sqrt(mean_squared_error(actual, guess))  # sqrt(12/4)
    r2 = r2_score(actual, guess)
    print(f"\nRegression example: MAE {mae:.3f}, RMSE {rmse:.3f}, R2 {r2:.3f}")

    # 6. Test report: results come from the checks, not typed in.
    tests = []

    def check(cid, inp, expected, actual_text, ok):
        tests.append({"case_id": cid, "input": inp, "expected": expected,
                      "actual": actual_text, "result": "PASS" if ok else "FAIL"})

    check("T1", "test set", "one prediction per row", str(pred.shape),
          pred.shape == y_test.shape)
    check("T2", "predictions", "labels within {0,1,2}", str(np.unique(pred).tolist()),
          set(pred) <= {0, 1, 2})
    check("T3", "confusion matrix", f"total = {len(y_test)}", str(cm.sum()),
          cm.sum() == len(y_test))
    rep = classification_report(y_test, pred, output_dict=True)["1"]
    check("T4", "class_1 manual vs sklearn", "match within 1e-9",
          f"{precision:.3f}/{recall:.3f}",
          np.isclose(precision, rep["precision"], atol=1e-9)
          and np.isclose(recall, rep["recall"], atol=1e-9))
    check("T5", "4 regression pairs", "MAE = 1.5", f"{mae}", np.isclose(mae, 1.5))
    check("T6", "perfect regression", "MAE = 0",
          f"{mean_absolute_error(actual, actual)}",
          np.isclose(mean_absolute_error(actual, actual), 0))
    one = model.predict(X_test[:1])
    check("T7", "single row (boundary)", "1 prediction", str(one.shape), one.shape == (1,))
    for cid, label, bad in [("T8", "empty input", X_test[:0]),
                            ("T9", "12 features instead of 13", X_test[:1, :12])]:
        try:
            model.predict(bad)
            check(cid, label, "ValueError", "no error", False)
        except ValueError:
            check(cid, label, "ValueError", "ValueError raised", True)
    report = pd.DataFrame(tests)
    report.to_csv(OUT / "test_report.csv", index=False)
    print("\nTest report\n", report.to_string(index=False))


if __name__ == "__main__":
    main()
