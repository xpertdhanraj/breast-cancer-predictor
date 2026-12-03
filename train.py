"""Train and compare classifiers on the Wisconsin Breast Cancer dataset.

Steps
1. Load the dataset bundled with scikit-learn (569 samples, 30 features).
2. Compare 4 models with 5-fold stratified cross-validation.
3. Tune the best one with GridSearchCV.
4. Evaluate on a held-out test set and save the model, metrics and charts.
"""
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.datasets import load_breast_cancer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "artifacts")
SEED = 42

MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=5000), {"clf__C": [0.01, 0.1, 1, 10]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED), {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 6]}),
    "SVM": (SVC(random_state=SEED), {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01]}),
    "KNN": (KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 9, 15]}),
}


def load_data():
    data = load_breast_cancer(as_frame=True)
    X = data.frame.drop(columns="target")
    # In sklearn, 0 = malignant and 1 = benign. Flip it so 1 means "malignant" (the class we care about).
    y = 1 - data.frame["target"]
    return X, y


def make_pipeline(estimator):
    return Pipeline([("scale", StandardScaler()), ("clf", estimator)])


def main(verbose=True):
    os.makedirs(OUT, exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 1) Compare models (F1 balances catching cancer cases against false alarms)
    comparison = {}
    for name, (est, _) in MODELS.items():
        scores = cross_val_score(make_pipeline(est), X_train, y_train, cv=cv, scoring="f1")
        comparison[name] = {"cv_f1_mean": round(scores.mean(), 4), "cv_f1_std": round(scores.std(), 4)}
        if verbose:
            print(f"{name:<20} CV F1 = {scores.mean():.4f} ± {scores.std():.4f}")

    best_name = max(comparison, key=lambda n: comparison[n]["cv_f1_mean"])
    est, grid = MODELS[best_name]

    # 2) Tune the winner
    search = GridSearchCV(make_pipeline(est), grid, cv=cv, scoring="f1", n_jobs=-1)
    search.fit(X_train, y_train)
    model = search.best_estimator_

    # 3) Evaluate on unseen test data
    pred = model.predict(X_test)
    scores_for_auc = model.decision_function(X_test) if hasattr(model, "decision_function") else model.predict_proba(X_test)[:, 1]
    metrics = {
        "best_model": best_name,
        "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
        "test_accuracy": round(accuracy_score(y_test, pred), 4),
        "test_precision": round(precision_score(y_test, pred), 4),
        "test_recall": round(recall_score(y_test, pred), 4),
        "test_f1": round(f1_score(y_test, pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, scores_for_auc), 4),
        "model_comparison": comparison,
    }
    if verbose:
        print(f"\nBest: {best_name} {metrics['best_params']}")
        for k in ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]:
            print(f"  {k:<16} {metrics[k]}")

    # 4) Save artifacts
    feature_medians = X.median().round(5).to_dict()
    joblib.dump({"model": model, "features": list(X.columns), "medians": feature_medians}, os.path.join(OUT, "model.joblib"))
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    X_test.assign(actual_malignant=y_test.values).to_csv(os.path.join(OUT, "test_samples.csv"), index=False)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Benign", "Malignant"], cmap="Purples", ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix · {best_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    imp = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=SEED, scoring="f1")
    top = pd.Series(imp.importances_mean, index=X.columns).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(top.index, top.values, color="#7c3aed")
    ax.set_title("Top 10 features (permutation importance)")
    ax.set_xlabel("Drop in F1 when shuffled")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "feature_importance.png"), dpi=150)
    plt.close(fig)

    names = list(comparison)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(names, [comparison[n]["cv_f1_mean"] for n in names], yerr=[comparison[n]["cv_f1_std"] for n in names],
           color=["#7c3aed" if n == best_name else "#c4b5fd" for n in names], capsize=4)
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("5-fold CV F1")
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "model_comparison.png"), dpi=150)
    plt.close(fig)

    return metrics


if __name__ == "__main__":
    main()
