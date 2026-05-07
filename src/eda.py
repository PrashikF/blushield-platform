"""Exploratory data analysis helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def _save_current_figure(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_churn_distribution(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Churn", palette="Set2", hue="Churn", legend=False)
    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Customer Count")
    _save_current_figure(output_path)


def plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    heatmap_df = df.copy()
    for column in heatmap_df.select_dtypes(include="object").columns:
        heatmap_df[column] = heatmap_df[column].astype("category").cat.codes

    plt.figure(figsize=(14, 9))
    sns.heatmap(
        heatmap_df.corr(numeric_only=True),
        cmap="coolwarm",
        linewidths=0.5,
        annot=False,
    )
    plt.title("Correlation Heatmap")
    _save_current_figure(output_path)


def plot_tenure_vs_churn(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Churn", y="tenure", palette="Set3", hue="Churn", legend=False)
    plt.title("Tenure vs Churn")
    _save_current_figure(output_path)


def plot_monthly_charges_vs_churn(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges",
        palette="pastel",
        hue="Churn",
        legend=False,
    )
    plt.title("Monthly Charges vs Churn")
    _save_current_figure(output_path)


def plot_contract_vs_churn(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(9, 5))
    sns.countplot(
        data=df,
        x="Contract",
        hue="Churn",
        palette="viridis",
    )
    plt.title("Contract Type vs Churn")
    plt.xticks(rotation=15)
    _save_current_figure(output_path)


def generate_eda_report(df: pd.DataFrame, figures_dir: Path) -> None:
    plot_churn_distribution(df, figures_dir / "churn_distribution.png")
    plot_correlation_heatmap(df, figures_dir / "correlation_heatmap.png")
    plot_tenure_vs_churn(df, figures_dir / "tenure_vs_churn.png")
    plot_monthly_charges_vs_churn(df, figures_dir / "monthly_charges_vs_churn.png")
    plot_contract_vs_churn(df, figures_dir / "contract_vs_churn.png")
