"""
Devixo Task 02 — reproducible heart-disease indicator model comparison.

Dataset:
  Kaggle: kam ilpytlak/personal-key-indicators-of-heart-disease
  Downloaded with KaggleHub. The 2022 CSV containing missing values is preferred.
  Target: HadHeartAttack (Yes/No).

The full cleaned dataset is audited and duplicate rows are removed. A reproducible,
stratified 12,000-row sample is used for model fitting so SVM/KNN remain practical
in a Colab runtime. All reported metrics are computed from a held-out test split.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
SAMPLE_SIZE = 12_000
TARGET = "HadHeartAttack"
DATASET_HANDLE = "kamilpytlak/personal-key-indicators-of-heart-disease"

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)


def locate_dataset(download_dir: str) -> Path:
    """Find the 2022 CSV with missing values; fall back to the clean 2022 file."""
    csv_files = list(Path(download_dir).rglob("*.csv"))
    preferred = [
        p for p in csv_files
        if "2022" in str(p).lower() and "with_nans" in p.name.lower()
    ]
    if not preferred:
        preferred = [
            p for p in csv_files
            if "2022" in str(p).lower() and "no_nans" in p.name.lower()
        ]
    if not preferred:
        raise FileNotFoundError(
            "Could not locate the Kaggle 2022 heart_2022 CSV. "
            f"CSV files found: {[str(p) for p in csv_files]}"
        )
    return preferred[0]


def download_dataset() -> Path:
    print("Downloading the public Kaggle dataset with KaggleHub...")
    downloaded = kagglehub.dataset_download(DATASET_HANDLE)
    path = locate_dataset(downloaded)
    print(f"Dataset file: {path}")
    return path


def load_and_audit(path: Path):
    df = pd.read_csv(path, low_memory=False)

    if TARGET not in df.columns:
        raise ValueError(
            f"Expected target '{TARGET}' was not found. "
            f"Available columns: {list(df.columns)}"
        )

    rows_before = len(df)
    missing_before = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    # Remove rows with an unknown/missing outcome; impute feature missingness below.
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(str).str.strip()
    df = df[df[TARGET].isin(["Yes", "No"])].copy()

    # Remove exact duplicate records before splitting to prevent train/test leakage.
    df = df.drop_duplicates().reset_index(drop=True)
    rows_after = len(df)

    if rows_after <= 1000:
        raise ValueError(
            f"Only {rows_after:,} unique usable records remain after cleaning; "
            "the assignment requires more than 1,000."
        )

    audit = {
        "dataset_name": "Personal Key Indicators of Heart Disease (2022)",
        "dataset_handle": DATASET_HANDLE,
        "dataset_url": "https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease",
        "source_file": path.name,
        "rows_before_cleaning": int(rows_before),
        "exact_duplicate_rows_detected_before_cleaning": int(duplicate_rows),
        "missing_cells_before_cleaning": int(missing_before),
        "rows_after_target_validation_and_duplicate_removal": int(rows_after),
        "columns": int(df.shape[1]),
        "feature_columns": int(df.shape[1] - 1),
        "target": TARGET,
        "target_distribution": {
            str(k): int(v) for k, v in df[TARGET].value_counts().items()
        },
        "missing_cells_after_duplicate_removal_before_imputation": int(df.isna().sum().sum()),
    }
    return df, audit


def build_preprocessor(X: pd.DataFrame):
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )
    return transformer, numeric_cols, categorical_cols


def make_models():
    return {
        "Linear Regression (Baseline)": LinearRegression(),
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, max_depth=12
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1, min_samples_leaf=2
        ),
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1),
        "SVM (Linear)": LinearSVC(
            class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000
        ),
    }


def main():
    dataset_path = download_dataset()
    df, audit = load_and_audit(dataset_path)

    # Reproducible stratified sample: full dataset size is still recorded in the audit.
    sample_n = min(SAMPLE_SIZE, len(df))
    sample_df, _unused = train_test_split(
        df, train_size=sample_n, random_state=RANDOM_STATE, stratify=df[TARGET]
    )
    sample_df = sample_df.reset_index(drop=True)

    X = sample_df.drop(columns=[TARGET])
    y = sample_df[TARGET].map({"No": 0, "Yes": 1}).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    _, numeric_cols, categorical_cols = build_preprocessor(X)
    models = make_models()

    results = {}
    reports = {}
    confusion_matrices = {}

    for name, estimator in models.items():
        model_preprocessor, _, _ = build_preprocessor(X)
        model = Pipeline(steps=[
            ("preprocessor", model_preprocessor),
            ("estimator", estimator),
        ])
        fit_started = time.perf_counter()
        model.fit(X_train, y_train)
        training_seconds = time.perf_counter() - fit_started

        raw_predictions = model.predict(X_test)
        if name == "Linear Regression (Baseline)":
            predictions = (np.asarray(raw_predictions) >= 0.5).astype(int)
        else:
            predictions = np.asarray(raw_predictions).astype(int)

        results[name] = {
            "Training Time (s)": training_seconds,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
        }
        reports[name] = classification_report(
            y_test, predictions, target_names=["No heart attack", "Heart attack"],
            zero_division=0
        )
        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        confusion_matrices[name] = cm.tolist()

        safe_name = (
            name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        )
        plt.figure(figsize=(5.5, 4.5))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No", "Yes"], yticklabels=["No", "Yes"]
        )
        plt.title(f"Confusion Matrix — {name}")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.tight_layout()
        plt.savefig(REPORTS / f"{safe_name}_confusion_matrix.png", dpi=180)
        plt.close()

        # Persist fitted pipelines for reproducibility and later inspection.
        joblib.dump(model, REPORTS / f"{safe_name}_pipeline.joblib")

    # Qualitative comparison used in the report and HTML results page.
    qualitative = {
        "Linear Regression (Baseline)": ("Simple, fast reference point.", "A regressor rather than a classifier; thresholding at 0.5 is not a calibrated classification rule."),
        "Logistic Regression": ("Interpretable linear classifier; efficient and supports class weighting.", "Linear decision boundary may miss nonlinear relationships; precision can be low on an imbalanced target."),
        "Decision Tree": ("Captures nonlinear rules and is relatively easy to explain.", "Can overfit and may be unstable to small changes in the data."),
        "Random Forest": ("Ensemble captures nonlinear interactions and reduces variance.", "Less interpretable and more resource-intensive; minority-class recall may remain limited."),
        "KNN": ("Simple, non-parametric method that captures local patterns.", "Prediction can be slow; sensitive to scaling, class imbalance, and neighborhood choice."),
        "SVM (Linear)": ("Effective high-dimensional linear classifier; supports class weighting.", "May underfit nonlinear patterns and can be sensitive to regularization and feature scaling."),
    }

    # Bonus: modest Random Forest grid search on training data only.
    tuning_pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor(X)[0]),
        ("estimator", RandomForestClassifier(
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
        )),
    ])
    param_grid = {
        "estimator__n_estimators": [100, 150],
        "estimator__max_depth": [None, 12],
    }
    grid_started = time.perf_counter()
    grid = GridSearchCV(
        tuning_pipeline, param_grid=param_grid, scoring="f1", cv=3,
        n_jobs=-1, refit=True, verbose=1
    )
    grid.fit(X_train, y_train)
    tuning_seconds = time.perf_counter() - grid_started
    tuned_predictions = grid.best_estimator_.predict(X_test)
    tuning_results = {
        "best_parameters": grid.best_params_,
        "best_mean_cv_f1": float(grid.best_score_),
        "test_accuracy": float(accuracy_score(y_test, tuned_predictions)),
        "test_precision": float(precision_score(y_test, tuned_predictions, zero_division=0)),
        "test_recall": float(recall_score(y_test, tuned_predictions, zero_division=0)),
        "test_f1_score": float(f1_score(y_test, tuned_predictions, zero_division=0)),
        "grid_search_training_time_seconds": float(tuning_seconds),
        "selection_metric": "F1-score; cross-validation on training split only",
    }
    (REPORTS / "grid_search_results.json").write_text(
        json.dumps(tuning_results, indent=2), encoding="utf-8"
    )
    joblib.dump(grid.best_estimator_, REPORTS / "random_forest_tuned_pipeline.joblib")

    results_df = pd.DataFrame(results).T.sort_values("F1 Score", ascending=False)
    results_df.to_csv(REPORTS / "model_comparison.csv", index_label="Model")
    qualitative_df = pd.DataFrame.from_dict(
        qualitative, orient="index", columns=["Advantages", "Limitations"]
    )
    qualitative_df.to_csv(REPORTS / "model_qualitative_comparison.csv", index_label="Model")

    audit.update({
        "sample_rows_used_for_modeling": int(len(sample_df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "models": list(models.keys()),
        "confusion_matrices": confusion_matrices,
    })
    (REPORTS / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    (REPORTS / "classification_reports.txt").write_text(
        "\n\n".join(f"{name}\n{report}" for name, report in reports.items()),
        encoding="utf-8"
    )

    best_model = results_df["F1 Score"].idxmax()
    html_rows = "".join(
        "<tr><td>" + name + "</td>" +
        "".join(f"<td>{value:.4f}</td>" for value in row) +
        "</tr>"
        for name, row in results_df[["Training Time (s)", "Accuracy", "Precision", "Recall", "F1 Score"]].iterrows()
    )
    qualitative_rows = "".join(
        f"<tr><td>{name}</td><td>{advantages}</td><td>{limitations}</td></tr>"
        for name, (advantages, limitations) in qualitative.items()
    )
    image_tags = "".join(
        "<h3>" + name + "</h3><img src=\"" +
        name.lower().replace(" ", "_").replace("(", "").replace(")", "") +
        "_confusion_matrix.png\" alt=\"Confusion matrix for " + name + "\">"
        for name in models
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Devixo Task 02 Results</title>
<style>body{{font:16px/1.6 Arial,sans-serif;max-width:1000px;margin:40px auto;padding:0 20px;color:#24313a}}
h1,h2{{color:#17324d}}table{{border-collapse:collapse;width:100%;margin:20px 0}}
th,td{{border:1px solid #d5dee5;padding:10px;text-align:left}}th{{background:#17324d;color:white}}
.note{{background:#fff4df;padding:14px;border-left:4px solid #d69a36}}
img{{max-width:620px;width:100%;height:auto;display:block;margin:10px 0 28px}}</style></head>
<body><h1>Devixo Solutions — Task 02</h1>
<h2>Build and Compare Machine Learning Models</h2>
<p><b>Student:</b> Shahlal Jaffir</p>
<p><b>Dataset:</b> Kaggle Personal Key Indicators of Heart Disease (2022)</p>
<p><b>Unique usable rows after duplicate removal:</b> {audit['rows_after_target_validation_and_duplicate_removal']:,}</p>
<p><b>Rows sampled for model comparison:</b> {len(sample_df):,} ({len(X_train):,} train / {len(X_test):,} test)</p>
<p><b>Best model by F1-score:</b> {best_model}</p>
<table><thead><tr><th>Model</th><th>Training time (s)</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-score</th></tr></thead>
<tbody>{html_rows}</tbody></table>
<h2>Advantages and Limitations</h2><table><thead><tr><th>Model</th><th>Advantages</th><th>Limitations</th></tr></thead><tbody>{qualitative_rows}</tbody></table>
<h2>Bonus: GridSearchCV</h2><p>Best parameters: {tuning_results['best_parameters']}</p><p>Best mean CV F1: {tuning_results['best_mean_cv_f1']:.4f}; tuned test F1: {tuning_results['test_f1_score']:.4f}; tuning time: {tuning_results['grid_search_training_time_seconds']:.2f} seconds.</p>
<div class="note"><b>Interpretation:</b> This dataset is based on survey responses and the target indicates a respondent's reported history of heart attack. It is an educational classification exercise, not a clinical diagnostic tool. The model comparison uses a fixed stratified sample of the cleaned dataset because SVM and KNN are computationally expensive on the full survey dataset.</div>
<h2>Confusion Matrices</h2>
{image_tags}
<p><b>Dataset source:</b> <a href="https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease">Kaggle — Personal Key Indicators of Heart Disease</a></p>
</body></html>"""
    (REPORTS / "task02_results.html").write_text(html, encoding="utf-8")

    print("\nDATASET AUDIT")
    print(json.dumps(audit, indent=2))
    print("\nMODEL COMPARISON (sorted by F1-score)")
    print(results_df.round(4).to_string())
    print(f"\nBest model by F1-score: {best_model}")
    print("\nGRID SEARCH RESULTS")
    print(json.dumps(tuning_results, indent=2))
    print(f"\nAll outputs saved in: {REPORTS}")


if __name__ == "__main__":
    main()
