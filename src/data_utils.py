"""Data loading, cleaning, and feature engineering utilities."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import ID_COLUMN, TARGET_COLUMN


def load_data(file_path: str | None = None) -> pd.DataFrame:
    """Load the Telco churn dataset."""
    if file_path is None:
        from src.config import DATA_PATH

        file_path = str(DATA_PATH)

    return pd.read_csv(file_path)


def basic_data_summary(df: pd.DataFrame) -> Dict[str, object]:
    """Return beginner-friendly dataset summary information."""
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataset and prepare it for analysis."""
    cleaned_df = df.copy()

    cleaned_df["TotalCharges"] = pd.to_numeric(
        cleaned_df["TotalCharges"], errors="coerce"
    )
    cleaned_df = cleaned_df.drop(columns=[ID_COLUMN], errors="ignore")

    # Median imputation is simple and stable for the small number of missing rows.
    cleaned_df["TotalCharges"] = cleaned_df["TotalCharges"].fillna(
        cleaned_df["TotalCharges"].median()
    )

    return cleaned_df


def add_feature_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Create extra business-friendly features."""
    featured_df = df.copy()

    tenure_bins = [-1, 12, 24, 48, 60, np.inf]
    tenure_labels = [
        "0-12 Months",
        "13-24 Months",
        "25-48 Months",
        "49-60 Months",
        "60+ Months",
    ]
    featured_df["tenure_group"] = pd.cut(
        featured_df["tenure"], bins=tenure_bins, labels=tenure_labels
    )

    charge_bins = [-np.inf, 35, 70, 100, np.inf]
    charge_labels = ["Low", "Medium", "High", "Very High"]
    featured_df["monthly_charge_category"] = pd.cut(
        featured_df["MonthlyCharges"], bins=charge_bins, labels=charge_labels
    )

    return featured_df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split the cleaned dataframe into features and target."""
    featured_df = add_feature_groups(df)
    X = featured_df.drop(columns=[TARGET_COLUMN])
    y = featured_df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    return X, y
