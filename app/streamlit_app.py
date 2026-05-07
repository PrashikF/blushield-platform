"""Modern Streamlit app for customer churn prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def apply_custom_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top right, rgba(29, 78, 216, 0.18), transparent 24%),
                radial-gradient(circle at left, rgba(16, 185, 129, 0.12), transparent 22%),
                linear-gradient(180deg, #f4f8fb 0%, #eef4f7 100%);
        }
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }
        .hero-card, .section-card, .result-card {
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 24px;
            padding: 1.4rem 1.5rem;
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.08);
            backdrop-filter: blur(10px);
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
        }
        .hero-card:hover, .section-card:hover, .result-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 22px 50px rgba(15, 23, 42, 0.12);
            border-color: rgba(37, 99, 235, 0.28);
        }
        .eyebrow {
            color: #0f766e;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
            font-size: 0.8rem;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            color: #0f172a;
            font-size: 2.2rem;
            font-weight: 800;
            margin: 0;
        }
        .hero-copy {
            color: #334155;
            margin-top: 0.6rem;
            line-height: 1.6;
        }
        .mini-stat {
            background: linear-gradient(135deg, rgba(219, 234, 254, 0.95), rgba(236, 253, 245, 0.9));
            border: 1px solid rgba(59, 130, 246, 0.12);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            height: 100%;
        }
        .mini-stat-label {
            color: #475569;
            font-size: 0.84rem;
            margin-bottom: 0.3rem;
        }
        .mini-stat-value {
            color: #0f172a;
            font-size: 1.15rem;
            font-weight: 800;
        }
        .section-title {
            color: #0f172a;
            font-size: 1.15rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }
        .section-copy {
            color: #475569;
            margin-bottom: 1rem;
        }
        .stButton > button {
            width: 100%;
            height: 3.2rem;
            border-radius: 999px;
            border: none;
            background: linear-gradient(135deg, #2563eb, #0f766e);
            color: white;
            font-size: 1rem;
            font-weight: 700;
            box-shadow: 0 14px 30px rgba(37, 99, 235, 0.24);
            transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease;
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            filter: brightness(1.03);
            box-shadow: 0 18px 36px rgba(15, 118, 110, 0.24);
        }
        .stButton > button:focus {
            outline: 3px solid rgba(37, 99, 235, 0.18);
        }
        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.18);
            padding: 1rem;
            border-radius: 18px;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
        }
        div[data-testid="stExpander"] {
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.18);
            background: rgba(255, 255, 255, 0.78);
        }
        .caption-chip {
            display: inline-block;
            margin-top: 0.5rem;
            padding: 0.35rem 0.65rem;
            border-radius: 999px;
            background: rgba(15, 118, 110, 0.1);
            color: #115e59;
            font-size: 0.8rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def estimate_total_charges(tenure: int, monthly_charges: float) -> float:
    """Estimate total charges for the lightweight UI flow."""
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
    """Auto-fill service-dependent attributes in the background."""
    if phone_service == "No":
        multiple_lines = "No phone service"
    else:
        multiple_lines = multiple_lines_choice

    if internet_service == "No":
        online_security = "No internet service"
        online_backup = "No internet service"
        device_protection = "No internet service"
        tech_support = "No internet service"
        streaming_tv = "No internet service"
        streaming_movies = "No internet service"
    else:
        online_security = online_security_choice
        online_backup = online_backup_choice
        device_protection = device_protection_choice
        tech_support = tech_support_choice
        streaming_tv = streaming_tv_choice
        streaming_movies = streaming_movies_choice

    return {
        "MultipleLines": multiple_lines,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
    }


def add_background_features(input_df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features used by the trained pipeline."""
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


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="eyebrow">Customer Retention Intelligence</div>
            <h1 class="hero-title">Predict churn with a simpler, smarter form</h1>
            <p class="hero-copy">
                The app keeps derived attributes in the background, hides fields that do not matter,
                and gives both guided and expert users a faster way to reach a decision.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_top_stats(mode: str, estimated_total: float, internet_service: str) -> None:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""
            <div class="mini-stat">
                <div class="mini-stat-label">Current Input Style</div>
                <div class="mini-stat-value">{mode}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="mini-stat">
                <div class="mini-stat-label">Estimated Total Charges</div>
                <div class="mini-stat-value">${estimated_total:,.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="mini-stat">
                <div class="mini-stat-label">Internet Profile</div>
                <div class="mini-stat-value">{internet_service}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def build_input_frame() -> tuple[pd.DataFrame, dict[str, str]]:
    st.sidebar.markdown("### Experience Mode")
    mode = st.sidebar.radio(
        "Choose a form style",
        ["Guided", "Expert"],
        help="Guided mode keeps the form lighter. Expert mode exposes a few more controls.",
    )

    st.sidebar.markdown(
        '<span class="caption-chip">Derived fields are calculated automatically</span>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        col_left, col_right = st.columns([1.05, 0.95])

        with col_left:
            st.markdown(
                """
                <div class="section-card">
                    <div class="section-title">Customer Snapshot</div>
                    <div class="section-copy">Start with the core profile details needed for prediction.</div>
                """,
                unsafe_allow_html=True,
            )
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with col_right:
            st.markdown(
                """
                <div class="section-card">
                    <div class="section-title">Billing And Services</div>
                    <div class="section-copy">Only relevant service fields appear, keeping the form cleaner.</div>
                """,
                unsafe_allow_html=True,
            )
            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=0.1,
            )
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

            if phone_service == "Yes":
                multiple_lines_choice = st.selectbox("Multiple Lines", ["No", "Yes"])
            else:
                st.info("Multiple lines will be marked as `No phone service` automatically.")
                multiple_lines_choice = "No"

            if internet_service != "No":
                online_security_choice = st.selectbox("Online Security", ["No", "Yes"])
                online_backup_choice = st.selectbox("Online Backup", ["No", "Yes"])
                device_protection_choice = st.selectbox("Device Protection", ["No", "Yes"])
                tech_support_choice = st.selectbox("Tech Support", ["No", "Yes"])
                streaming_tv_choice = st.selectbox("Streaming TV", ["No", "Yes"])
                streaming_movies_choice = st.selectbox("Streaming Movies", ["No", "Yes"])
            else:
                st.info("Internet-related attributes will be filled as `No internet service` in the background.")
                online_security_choice = "No"
                online_backup_choice = "No"
                device_protection_choice = "No"
                tech_support_choice = "No"
                streaming_tv_choice = "No"
                streaming_movies_choice = "No"

            estimated_total = estimate_total_charges(tenure, monthly_charges)
            total_charges = estimated_total

            if mode == "Expert":
                with st.expander("Expert Controls", expanded=False):
                    st.caption("Experienced users can override the estimated total charges if needed.")
                    total_charges = st.number_input(
                        "Total Charges Override",
                        min_value=0.0,
                        max_value=10000.0,
                        value=float(estimated_total),
                        step=0.1,
                    )

            st.markdown("</div>", unsafe_allow_html=True)

        render_top_stats(mode, estimated_total, internet_service)
        submitted = st.form_submit_button("Predict Churn Risk")

    derived_services = derive_service_fields(
        phone_service=phone_service,
        internet_service=internet_service,
        multiple_lines_choice=multiple_lines_choice,
        online_security_choice=online_security_choice,
        online_backup_choice=online_backup_choice,
        device_protection_choice=device_protection_choice,
        tech_support_choice=tech_support_choice,
        streaming_tv_choice=streaming_tv_choice,
        streaming_movies_choice=streaming_movies_choice,
    )

    input_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "InternetService": internet_service,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        **derived_services,
    }

    input_df = add_background_features(pd.DataFrame([input_data]))

    context = {
        "submitted": submitted,
        "mode": mode,
        "estimated_total": f"${estimated_total:,.2f}",
        "tenure_group": str(input_df.loc[0, "tenure_group"]),
        "monthly_charge_category": str(input_df.loc[0, "monthly_charge_category"]),
    }
    return input_df, context


def render_result(churn_probability: float, churn_prediction: int, context: dict[str, str]) -> None:
    label = "Yes" if churn_prediction == 1 else "No"
    tone = "likely to churn" if churn_prediction == 1 else "likely to stay"
    st.markdown(
        f"""
        <div class="result-card">
            <div class="eyebrow">Prediction Result</div>
            <div class="hero-title" style="font-size: 1.65rem;">Customer is {tone}</div>
            <p class="hero-copy">
                The model predicts <strong>{label}</strong> with a churn probability of
                <strong>{churn_probability:.2%}</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Churn Probability", f"{churn_probability:.2%}")
    with col2:
        st.metric("Tenure Group", context["tenure_group"])
    with col3:
        st.metric("Monthly Charge Band", context["monthly_charge_category"])

    if churn_prediction == 1:
        st.warning("Retention action is recommended for this customer profile.")
    else:
        st.success("This profile looks comparatively stable based on the trained model.")

    with st.expander("See what was calculated in the background", expanded=False):
        st.write(
            {
                "input_mode": context["mode"],
                "estimated_total_charges": context["estimated_total"],
                "tenure_group": context["tenure_group"],
                "monthly_charge_category": context["monthly_charge_category"],
            }
        )


def main() -> None:
    st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊", layout="wide")
    apply_custom_styles()
    render_header()

    if not MODEL_PATH.exists():
        st.error("Model file not found. Please run `python -m src.train` first.")
        return

    model = load_model()
    input_df, context = build_input_frame()

    if context["submitted"]:
        churn_probability = model.predict_proba(input_df)[0][1]
        churn_prediction = int(model.predict(input_df)[0])
        render_result(churn_probability, churn_prediction, context)
    else:
        st.info("Fill in the form and click `Predict Churn Risk` to see the result.")


if __name__ == "__main__":
    main()
