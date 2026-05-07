# BluShield Platform

This project builds an end-to-end customer risk prediction system using the IBM Telco dataset. It covers data cleaning, EDA, feature engineering, model comparison, model selection, model saving, and a Streamlit web app for prediction.

## Project Structure

```text
customer-churn-project/
|-- app/
|   |-- streamlit_app.py
|-- data/
|   |-- raw/
|   |   |-- WA_Fn-UseC_-Telco-Customer-Churn.csv
|   |-- processed/
|-- models/
|   |-- best_churn_model.joblib
|   |-- best_model_summary.json
|-- notebooks/
|-- reports/
|   |-- data_summary.json
|   |-- model_metrics.json
|   |-- figures/
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- data_utils.py
|   |-- eda.py
|   |-- modeling.py
|   |-- train.py
|-- requirements.txt
|-- README.md
```

## What The Project Does

1. Loads the IBM Telco churn dataset using pandas.
2. Cleans the data and converts `TotalCharges` to numeric.
3. Drops the `customerID` column.
4. Creates extra features like `tenure_group` and `monthly_charge_category`.
5. Generates EDA plots using matplotlib and seaborn.
6. Trains Logistic Regression, Random Forest, and XGBoost models.
7. Compares models using accuracy, precision, recall, F1-score, and ROC-AUC.
8. Saves the best model using joblib.
9. Launches a Streamlit app for prediction.

## How To Run

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Train the models

```powershell
python -m src.train
```

### 4. Run the Streamlit app

```powershell
streamlit run app/streamlit_app.py
```

### 5. Run the Flask web app without Streamlit

```powershell
python app/flask_app.py
```

Then open `http://127.0.0.1:5000` in your browser.

## Outputs Generated

- `reports/data_summary.json`: basic dataset information
- `reports/model_metrics.json`: evaluation metrics for all models
- `reports/figures/`: EDA plots, confusion matrices, ROC curves, and feature importance
- `models/best_churn_model.joblib`: saved best model
- `models/best_model_summary.json`: selected model details

## Beginner Notes

- `Recall` is especially important in churn prediction because it tells us how many actual churners we successfully identify.
- `ROC-AUC` helps compare models across different classification thresholds.
- The Streamlit app uses the exact same trained pipeline, so preprocessing stays consistent between training and prediction.
