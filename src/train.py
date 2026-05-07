"""Training entry point for the customer churn prediction project."""

from __future__ import annotations

import json

from sklearn.model_selection import train_test_split

from src.config import DATA_PATH, FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from src.data_utils import basic_data_summary, clean_data, load_data, split_features_target
from src.eda import generate_eda_report
from src.modeling import (
    build_model_pipelines,
    compare_models,
    save_confusion_matrix,
    save_feature_importance,
    save_metrics_report,
    save_model_artifact,
    save_roc_curve,
    save_shap_summary,
)


def main() -> None:
    print("Loading dataset...")
    raw_df = load_data(str(DATA_PATH))

    print("Generating dataset summary...")
    summary = basic_data_summary(raw_df)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORTS_DIR / "data_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)
    print(json.dumps(summary, indent=2))

    print("Cleaning data and creating EDA plots...")
    cleaned_df = clean_data(raw_df)
    generate_eda_report(cleaned_df, FIGURES_DIR)

    print("Preparing features and target...")
    X, y = split_features_target(cleaned_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("Training models...")
    models = build_model_pipelines(X_train)
    if "xgboost" not in models:
        print("XGBoost is not installed, so that model will be skipped for this run.")
    best_model_summary, trained_models, evaluation_results = compare_models(
        models, X_train, X_test, y_train, y_test
    )

    print("Saving evaluation outputs...")
    save_metrics_report(evaluation_results, REPORTS_DIR / "model_metrics.json")
    for model_name, result in evaluation_results.items():
        save_confusion_matrix(
            model_name, result, FIGURES_DIR / f"{model_name}_confusion_matrix.png"
        )
        save_roc_curve(model_name, result, FIGURES_DIR / f"{model_name}_roc_curve.png")

    if "random_forest" in trained_models:
        save_feature_importance(
            trained_models["random_forest"],
            FIGURES_DIR / "random_forest_feature_importance.png",
        )
        save_shap_summary(
            trained_models["random_forest"],
            X_test.head(200),
            FIGURES_DIR / "random_forest_shap_summary.png",
        )

    best_model_name = best_model_summary["model_name"]
    best_model = trained_models[best_model_name]
    save_model_artifact(best_model, MODELS_DIR / "best_churn_model.joblib")

    with (MODELS_DIR / "best_model_summary.json").open("w", encoding="utf-8") as file:
        json.dump(best_model_summary, file, indent=4)

    print(f"Best model selected: {best_model_name}")
    print(json.dumps(best_model_summary["metrics"], indent=2))
    print(f"Saved model to: {MODELS_DIR / 'best_churn_model.joblib'}")


if __name__ == "__main__":
    main()
