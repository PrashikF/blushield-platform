"""Training, evaluation, and model persistence helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, list[str], list[str]]:
    numeric_columns = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_columns = X.select_dtypes(include=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_columns),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ]
    )

    return preprocessor, numeric_columns, categorical_columns


def build_model_pipelines(X: pd.DataFrame) -> Dict[str, Pipeline]:
    preprocessor, _, _ = build_preprocessor(X)

    pipelines = {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", RandomForestClassifier(n_estimators=300, random_state=42)),
            ]
        ),
    }

    if XGBClassifier is not None:
        pipelines["xgboost"] = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        random_state=42,
                    ),
                ),
            ]
        )

    return pipelines


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, object]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "roc_curve": roc_curve(y_test, y_prob),
    }
    return metrics


def compare_models(
    models: Dict[str, Pipeline], X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series
) -> Tuple[dict, Dict[str, Pipeline], Dict[str, Dict[str, object]]]:
    trained_models: Dict[str, Pipeline] = {}
    evaluation_results: Dict[str, Dict[str, object]] = {}

    for model_name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        trained_models[model_name] = pipeline
        evaluation_results[model_name] = evaluate_model(pipeline, X_test, y_test)

    ranking_df = (
        pd.DataFrame(
            [
                {
                    "model": name,
                    "accuracy": result["accuracy"],
                    "precision": result["precision"],
                    "recall": result["recall"],
                    "f1_score": result["f1_score"],
                    "roc_auc": result["roc_auc"],
                }
                for name, result in evaluation_results.items()
            ]
        )
        .sort_values(by=["recall", "roc_auc"], ascending=False)
        .reset_index(drop=True)
    )

    best_model_name = ranking_df.loc[0, "model"]
    best_model_summary = {
        "model_name": best_model_name,
        "metrics": ranking_df.iloc[0].to_dict(),
    }

    return best_model_summary, trained_models, evaluation_results


def save_metrics_report(evaluation_results: Dict[str, Dict[str, object]], output_path: Path) -> None:
    serializable_results = {}
    for model_name, result in evaluation_results.items():
        serializable_results[model_name] = {
            key: value
            for key, value in result.items()
            if key not in {"roc_curve"}
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(serializable_results, file, indent=4)


def save_confusion_matrix(model_name: str, result: Dict[str, object], output_path: Path) -> None:
    cm = np.array(result["confusion_matrix"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_roc_curve(model_name: str, result: Dict[str, object], output_path: Path) -> None:
    fpr, tpr, _ = result["roc_curve"]
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {result['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC-AUC Curve - {model_name}")
    plt.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_feature_importance(random_forest_pipeline: Pipeline, output_path: Path) -> None:
    preprocessor = random_forest_pipeline.named_steps["preprocessor"]
    model = random_forest_pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        )
        .sort_values(by="importance", ascending=False)
        .head(20)
    )

    plt.figure(figsize=(10, 7))
    sns.barplot(
        data=importance_df,
        x="importance",
        y="feature",
        hue="feature",
        palette="mako",
        dodge=False,
        legend=False,
    )
    plt.title("Top 20 Feature Importances - Random Forest")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    importance_df.to_csv(output_path.with_suffix(".csv"), index=False)


def save_shap_summary(
    random_forest_pipeline: Pipeline,
    X_sample: pd.DataFrame,
    output_path: Path,
) -> bool:
    try:
        import shap
    except ImportError:
        return False

    preprocessor = random_forest_pipeline.named_steps["preprocessor"]
    model = random_forest_pipeline.named_steps["model"]

    transformed_sample = preprocessor.transform(X_sample)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(transformed_sample)

    plt.figure()
    shap.summary_plot(
        shap_values[1] if isinstance(shap_values, list) else shap_values,
        transformed_sample,
        feature_names=feature_names,
        show=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return True


def save_model_artifact(model: Pipeline, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
