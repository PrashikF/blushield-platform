"""Flask web app for customer churn prediction."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PATH
from src.data_utils import clean_data, load_data, split_features_target

MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"

app = Flask(__name__)


def train_fallback_model() -> Pipeline:
    """Train a lightweight fallback model when the saved artifact cannot load."""
    raw_df = load_data(str(DATA_PATH))
    cleaned_df = clean_data(raw_df)
    X, y = split_features_target(cleaned_df)

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    numeric_columns = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_columns = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_columns),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ]
    )

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    model_pipeline.fit(X_train, y_train)
    return model_pipeline


def load_prediction_model() -> tuple[Pipeline | None, str | None]:
    if not MODEL_PATH.exists():
        return train_fallback_model(), (
            "Saved model file was not found. The app is using a locally trained Logistic Regression fallback."
        )

    try:
        return joblib.load(MODEL_PATH), None
    except ModuleNotFoundError:
        return train_fallback_model(), (
            "Saved model required an unavailable dependency, so the app switched to a locally trained Logistic Regression fallback."
        )


model, model_notice = load_prediction_model()


def estimate_total_charges(tenure: int, monthly_charges: float) -> float:
    return round(max(tenure, 0) * monthly_charges, 2)


def derive_service_fields(
    phone_service: str,
    internet_service: str,
    multiple_lines_choice: str,
    online_security_choice: str,
    online_backup_choice: str,
    device_protection_choice: str,
    tech_support_choice: str,
    streaming_tv_choice: str,
    streaming_movies_choice: str,
) -> dict[str, str]:
    if phone_service == "No":
        multiple_lines = "No phone service"
    else:
        multiple_lines = multiple_lines_choice

    if internet_service == "No":
        return {
            "MultipleLines": multiple_lines,
            "OnlineSecurity": "No internet service",
            "OnlineBackup": "No internet service",
            "DeviceProtection": "No internet service",
            "TechSupport": "No internet service",
            "StreamingTV": "No internet service",
            "StreamingMovies": "No internet service",
        }

    return {
        "MultipleLines": multiple_lines,
        "OnlineSecurity": online_security_choice,
        "OnlineBackup": online_backup_choice,
        "DeviceProtection": device_protection_choice,
        "TechSupport": tech_support_choice,
        "StreamingTV": streaming_tv_choice,
        "StreamingMovies": streaming_movies_choice,
    }


def add_background_features(input_df: pd.DataFrame) -> pd.DataFrame:
    enriched_df = input_df.copy()
    enriched_df["tenure_group"] = pd.cut(
        enriched_df["tenure"],
        bins=[-1, 12, 24, 48, 60, float("inf")],
        labels=["0-12 Months", "13-24 Months", "25-48 Months", "49-60 Months", "60+ Months"],
    )
    enriched_df["monthly_charge_category"] = pd.cut(
        enriched_df["MonthlyCharges"],
        bins=[float("-inf"), 35, 70, 100, float("inf")],
        labels=["Low", "Medium", "High", "Very High"],
    )
    return enriched_df


def build_prediction_frame(form_data: dict[str, str]) -> tuple[pd.DataFrame, dict[str, str]]:
    tenure = int(form_data["tenure"])
    monthly_charges = float(form_data["MonthlyCharges"])
    expert_total = form_data.get("TotalChargesOverride", "").strip()
    total_charges = (
        float(expert_total) if expert_total else estimate_total_charges(tenure, monthly_charges)
    )

    derived_services = derive_service_fields(
        phone_service=form_data["PhoneService"],
        internet_service=form_data["InternetService"],
        multiple_lines_choice=form_data.get("MultipleLines", "No"),
        online_security_choice=form_data.get("OnlineSecurity", "No"),
        online_backup_choice=form_data.get("OnlineBackup", "No"),
        device_protection_choice=form_data.get("DeviceProtection", "No"),
        tech_support_choice=form_data.get("TechSupport", "No"),
        streaming_tv_choice=form_data.get("StreamingTV", "No"),
        streaming_movies_choice=form_data.get("StreamingMovies", "No"),
    )

    input_data = {
        "gender": form_data["gender"],
        "SeniorCitizen": int(form_data["SeniorCitizen"]),
        "Partner": form_data["Partner"],
        "Dependents": form_data["Dependents"],
        "tenure": tenure,
        "PhoneService": form_data["PhoneService"],
        "InternetService": form_data["InternetService"],
        "Contract": form_data["Contract"],
        "PaperlessBilling": form_data["PaperlessBilling"],
        "PaymentMethod": form_data["PaymentMethod"],
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        **derived_services,
    }

    input_df = add_background_features(pd.DataFrame([input_data]))
    context = {
        "estimated_total": f"{estimate_total_charges(tenure, monthly_charges):,.2f}",
        "tenure_group": str(input_df.loc[0, "tenure_group"]),
        "monthly_charge_category": str(input_df.loc[0, "monthly_charge_category"]),
    }
    return input_df, context


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    form_values = request.form.to_dict() if request.method == "POST" else {}

    if model is None:
        error = "Model file not found. Run `python -m src.train` first."
        return render_template(
            "index.html",
            result=result,
            error=error,
            model_notice=model_notice,
            form_values=form_values,
        )

    if request.method == "POST":
        try:
            input_df, context = build_prediction_frame(form_values)
            churn_probability = float(model.predict_proba(input_df)[0][1])
            churn_prediction = int(model.predict(input_df)[0])

            result = {
                "probability": f"{churn_probability:.2%}",
                "prediction": "Yes" if churn_prediction == 1 else "No",
                "tone": "likely to churn" if churn_prediction == 1 else "likely to stay",
                "status_class": "risk" if churn_prediction == 1 else "safe",
                **context,
            }
        except Exception as exc:
            error = f"Unable to make prediction: {exc}"

    return render_template(
        "index.html",
        result=result,
        error=error,
        model_notice=model_notice,
        form_values=form_values,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001)
