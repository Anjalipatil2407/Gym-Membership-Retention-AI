
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================
st.set_page_config(
    page_title="Gym Retention AI",
    page_icon="💪",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "gym_cancellation_model.pkl"
DATA_PATH = BASE_DIR / "gym_members_dataset.csv"
SAVED_PATH = BASE_DIR / "gym_saved_members.csv"

FEATURES = [
    "plan_type",
    "payment_failures",
    "monthly_visits",
    "days_since_last_visit"
]

PLAN_OPTIONS = ["Basic", "Premium", "Pro"]

# ==========================================================
# THEME
# ==========================================================
st.markdown("""
<style>
:root {
    color-scheme: light !important;
}

.stApp {
    background: #FCF4E7 !important;
    color: #3F211C !important;
}

[data-testid="stAppViewContainer"],
[data-testid="stHeader"],
[data-testid="stMain"] {
    background: #FCF4E7 !important;
}

.main .block-container {
    max-width: 1320px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Main text and headings */
h1, h2, h3, h4, h5, h6,
p, label,
[data-testid="stMarkdownContainer"],
[data-testid="stCaptionContainer"] {
    color: #3F211C;
}

/* Input labels */
[data-testid="stTextInput"] label,
[data-testid="stNumberInput"] label,
[data-testid="stSelectbox"] label {
    color: #3F211C !important;
    font-weight: 600 !important;
}

/* Text input */
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="input"] > div,
[data-testid="stTextInput"] input {
    background: #FFFFFF !important;
    color: #241713 !important;
    -webkit-text-fill-color: #241713 !important;
    caret-color: #241713 !important;
    border-color: #A98A7A !important;
    opacity: 1 !important;
}

[data-testid="stTextInput"] input::placeholder {
    color: #76645B !important;
    -webkit-text-fill-color: #76645B !important;
    opacity: 1 !important;
}

/* Number input */
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="input"] > div,
[data-testid="stNumberInput"] input {
    background: #FFFFFF !important;
    color: #241713 !important;
    -webkit-text-fill-color: #241713 !important;
    caret-color: #241713 !important;
    border-color: #A98A7A !important;
    opacity: 1 !important;
}

[data-testid="stNumberInput"] button {
    background: #F3E5D8 !important;
    color: #3F211C !important;
    border: 0 !important;
}

/* Select box */
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: #FFFFFF !important;
    color: #241713 !important;
    border-color: #A98A7A !important;
}

[data-testid="stSelectbox"] input,
[data-testid="stSelectbox"] [role="combobox"],
[data-testid="stSelectbox"] [data-baseweb="select"] span {
    color: #241713 !important;
    -webkit-text-fill-color: #241713 !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"],
[role="option"] {
    background: #FFFFFF !important;
    color: #241713 !important;
}

[role="option"] * {
    color: #241713 !important;
}

/* Form panel */
[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.55) !important;
    border: 1px solid #EBD5C7 !important;
    border-radius: 12px !important;
    padding: 18px !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] button {
    background: #3F211C !important;
    color: #FFFFFF !important;
    border: 1px solid #3F211C !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    min-height: 42px;
}

.stButton > button *,
.stDownloadButton > button *,
[data-testid="stFormSubmitButton"] button * {
    color: #FFFFFF !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] button:hover {
    background: #6D4538 !important;
    border-color: #6D4538 !important;
}

/* Metric cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #EBD5C7;
    border-radius: 11px;
    padding: 14px 16px;
    min-height: 92px;
}

.metric-label {
    color: #765B50 !important;
    font-size: 13px;
    margin-bottom: 5px;
}

.metric-value {
    color: #3F211C !important;
    font-size: 24px;
    line-height: 1.25;
    font-weight: 650;
    overflow-wrap: anywhere;
}

/* RESULT PANELS */
.info-box, .offer-box, .queue-box {
    background: #363B45 !important;
    color: #FFFFFF !important;
    padding: 16px 18px !important;
    border: 1px solid #555D69 !important;
    border-radius: 9px !important;
    margin: 10px 0 16px 0 !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

.info-box *, .offer-box *, .queue-box * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
    visibility: visible !important;
}

.info-box p, .offer-box p, .queue-box p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    margin: 0 !important;
    font-size: 15px !important;
}

/* MEMBER ID */
[data-testid="stTextInput"] input {
    background: #363B45 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFFFFF !important;
    border-color: #A98A7A !important;
    opacity: 1 !important;
}

[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="input"] > div {
    background: #363B45 !important;
    color: #FFFFFF !important;
}

/* MEMBERSHIP PLAN */
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stSelectbox"] [role="combobox"] {
    background: #302D2B !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}

[data-testid="stSelectbox"] svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

/* Opened dropdown options */
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"],
[role="option"] {
    background: #FFFFFF !important;
    color: #241713 !important;
}

[role="option"] * {
    color: #241713 !important;
    -webkit-text-fill-color: #241713 !important;
}

/* Tables and dividers */
[data-testid="stDataFrame"] {
    border: 1px solid #D8C2B4;
    border-radius: 8px;
}

hr {
    border-color: #C8B8A9 !important;
}

/* Queue message */
.queue-box,
.queue-box p,
.queue-box * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# LOAD MODEL AND DATASET
# ==========================================================
@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_dataset(path):
    return pd.read_csv(path)


if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Keep gym_cancellation_model.pkl "
        "in the same folder as app.py."
    )
    st.stop()


try:
    model = load_model(str(MODEL_PATH))
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()


members = None

if DATA_PATH.exists():
    try:
        members = load_dataset(str(DATA_PATH))
    except Exception as error:
        st.error(f"Could not read gym_members_dataset.csv: {error}")
        st.stop()


required_columns = [
    "member_id",
    "plan_type",
    "payment_failures",
    "monthly_visits",
    "days_since_last_visit",
    "cancelled"
]

if members is not None:

    missing = [
        column for column in required_columns
        if column not in members.columns
    ]

    if missing:
        st.error(
            f"Dataset is missing these columns: {', '.join(missing)}"
        )
        st.stop()

    members["member_id"] = (
        members["member_id"].astype(str).str.strip().str.upper()
    )

    for column in [
        "payment_failures",
        "monthly_visits",
        "days_since_last_visit",
        "cancelled"
    ]:
        members[column] = pd.to_numeric(
            members[column], errors="coerce"
        )


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================
def get_risk(probability):

    if probability < 0.30:
        return "Low"

    if probability < 0.60:
        return "Medium"

    return "High"


def get_offer(risk):

    if risk == "High":
        return "Personal Training Session"

    if risk == "Medium":
        return "Free Group Fitness Class"

    return "Loyalty Reward"


def make_prediction(input_data):

    probability = float(
        model.predict_proba(input_data[FEATURES])[0][1]
    )

    risk = get_risk(probability)

    prediction = (
        "Likely to Cancel"
        if probability >= 0.50
        else "Not Likely to Cancel"
    )

    return probability, risk, prediction, get_offer(risk)


def metric_card(label, value):

    st.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'</div>',
        unsafe_allow_html=True
    )


def style_axis(ax):

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(axis="y", alpha=0.20)
    ax.set_axisbelow(True)

    ax.tick_params(axis="x", labelsize=9, pad=5)
    ax.tick_params(axis="y", labelsize=9)


# ==========================================================
# HEADER AND TABS
# ==========================================================
st.markdown(
    "<h1>💪 Gym Retention AI</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "An intelligent membership cancellation risk prediction system."
)

st.divider()

tab1, tab2 = st.tabs([
    "👤 Member Risk Scorer",
    "📊 All Members Analysis"
])


# ==========================================================
# TAB 1 - INDIVIDUAL MEMBER PREDICTION
# ==========================================================
with tab1:

    st.header("Member Cancellation Prediction")

    st.write(
        "Enter the member details below to calculate their cancellation risk."
    )

    st.caption(
        "Member ID is a reference label. The prediction is calculated "
        "from the four membership details."
    )

    if "prediction_result" not in st.session_state:
        st.session_state.prediction_result = None

    if "retention_queue" not in st.session_state:
        st.session_state.retention_queue = []

    # MEMBER INPUT FORM
    with st.form(
        "member_prediction_form",
        clear_on_submit=False
    ):

        col1, col2 = st.columns(2, gap="large")

        with col1:

            member_id = st.text_input(
                "Member ID",
                placeholder="Example: M009 or M540",
                key="member_id_input",
                help="Enter a label for this member. It is not an automatic dataset lookup."
            )

            monthly_visits = st.number_input(
                "Monthly Gym Visits",
                min_value=0,
                max_value=31,
                value=5,
                step=1,
                key="monthly_visits_input"
            )

            plan_type = st.selectbox(
                "Membership Plan",
                PLAN_OPTIONS,
                index=0,
                key="membership_plan_input"
            )

        with col2:

            payment_failures = st.number_input(
                "Payment Failures",
                min_value=0,
                max_value=3,
                value=0,
                step=1,
                key="payment_failures_input",
                help="Enter a whole number from 0 to 3. This is a numeric model feature."
            )

            days_since_last_visit = st.number_input(
                "Days Since Last Visit",
                min_value=0,
                max_value=365,
                value=7,
                step=1,
                key="days_since_last_visit_input"
            )

        predict_submitted = st.form_submit_button(
            "Predict Cancellation Risk",
            type="primary",
            use_container_width=True
        )

    # PREDICTION
    if predict_submitted:

        if not member_id.strip():

            st.error("Please enter a Member ID.")

            st.session_state.prediction_result = None

        else:

            entered_data = pd.DataFrame([{
                "plan_type": plan_type,
                "payment_failures": int(payment_failures),
                "monthly_visits": int(monthly_visits),
                "days_since_last_visit": int(days_since_last_visit)
            }], columns=FEATURES)

            probability, risk, prediction, offer = make_prediction(
                entered_data
            )

            st.session_state.prediction_result = {
                "member_id": member_id.strip().upper(),
                "plan_type": plan_type,
                "monthly_visits": int(monthly_visits),
                "payment_failures": int(payment_failures),
                "days_since_last_visit": int(days_since_last_visit),
                "probability": probability,
                "risk": risk,
                "prediction": prediction,
                "offer": offer
            }

    # DISPLAY RESULTS
    result = st.session_state.prediction_result

    if result is not None:

        st.divider()

        st.header("Prediction Results")

        c1, c2, c3 = st.columns(3, gap="medium")

        with c1:
            metric_card(
                "Cancellation Probability",
                f"{result['probability'] * 100:.1f}%"
            )

        with c2:
            metric_card(
                "Risk Category",
                result["risk"]
            )

        with c3:
            metric_card(
                "Prediction",
                result["prediction"]
            )

        # RISK LEVEL
        st.markdown("### Cancellation Risk Level")

        st.progress(
            float(np.clip(result["probability"], 0, 1))
        )

        if result["risk"] == "High":

            explanation = (
                "Contact the member and offer personalized support."
            )

        elif result["risk"] == "Medium":

            explanation = (
                "Monitor the member and encourage regular visits."
            )

        else:

            explanation = (
                "The member currently shows a lower cancellation risk."
            )

        st.markdown(
            f'<div class="info-box"><p>{explanation}</p></div>',
            unsafe_allow_html=True
        )

        # RETENTION OFFER
        st.markdown("### Recommended Retention Offer")

        st.markdown(
            f'<div class="offer-box"><p>{result["offer"]}</p></div>',
            unsafe_allow_html=True
        )

        # MEMBER SUMMARY
        st.markdown("### Member Summary")

        summary = pd.DataFrame([{
            "Member ID": result["member_id"],
            "Membership Plan": result["plan_type"],
            "Monthly Visits": result["monthly_visits"],
            "Payment Failures": result["payment_failures"],
            "Days Since Last Visit": result["days_since_last_visit"],
            "Cancellation Probability": (
                f"{result['probability'] * 100:.1f}%"
            ),
            "Risk": result["risk"],
            "Prediction": result["prediction"],
            "Recommended Offer": result["offer"]
        }])

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        # SAVE MEMBER TO ALL MEMBERS ANALYSIS
        st.markdown("### Save Member")

        if st.button(
            "Save Member to All Members Analysis",
            key="save_member_button",
            use_container_width=True
        ):

            if SAVED_PATH.exists():
                saved_data = pd.read_csv(SAVED_PATH)
            else:
                saved_data = pd.DataFrame(columns=required_columns)

            existing_ids = set()

            if members is not None:
                existing_ids.update(
                    members["member_id"].astype(str).str.upper()
                )

            if not saved_data.empty:
                existing_ids.update(
                    saved_data["member_id"].astype(str).str.upper()
                )

            new_id = result["member_id"].upper()

            if new_id in existing_ids:

                # UPDATED: WHITE DUPLICATE-MEMBER MESSAGE
                st.markdown(
                    f'<div style="'
                    f'background-color: #363B45 !important; '
                    f'color: #FFFFFF !important; '
                    f'-webkit-text-fill-color: #FFFFFF !important; '
                    f'padding: 12px 16px; '
                    f'border: 1px solid #555D69; '
                    f'border-radius: 8px; '
                    f'margin: 10px 0;">'
                    f'<span style="'
                    f'color: #FFFFFF !important; '
                    f'-webkit-text-fill-color: #FFFFFF !important;">'
                    f'{new_id} already exists in the dataset or saved members.'
                    f'</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            else:

                new_member = pd.DataFrame([{
                    "member_id": new_id,
                    "plan_type": result["plan_type"],
                    "payment_failures": result["payment_failures"],
                    "monthly_visits": result["monthly_visits"],
                    "days_since_last_visit": result["days_since_last_visit"],
                    "cancelled": np.nan
                }])

                saved_data = pd.concat(
                    [saved_data, new_member],
                    ignore_index=True
                )

                saved_data.to_csv(SAVED_PATH, index=False)

                st.success(
                    f"{new_id} has been saved! It will appear in All Members Analysis."
                )

                st.rerun()

        st.caption(
            "New members are stored separately from the original dataset. "
            "Their actual cancellation status remains unknown until recorded."
        )

        # RETENTION ACTION
        st.markdown("### Retention Action")

        already_queued = any(
            item["Member ID"] == result["member_id"]
            for item in st.session_state.retention_queue
        )

        if already_queued:

            st.markdown(
                f'<p style="color: white !important; '
                f'-webkit-text-fill-color: white !important;">'
                f'A demo retention offer for {result["member_id"]} '
                f'is already in the queue.</p>',
                unsafe_allow_html=True
            )

        else:

            if st.button(
                "Queue Retention Offer",
                key="queue_offer_button"
            ):

                st.session_state.retention_queue.append({
                    "Member ID": result["member_id"],
                    "Risk": result["risk"],
                    "Recommended Offer": result["offer"]
                })

                st.rerun()

        st.caption(
            "Demo only: this adds the offer to an in-app session queue. "
            "It does not send an email or notification."
        )

        if st.session_state.retention_queue:

            with st.expander("View Retention Queue"):

                st.dataframe(
                    pd.DataFrame(st.session_state.retention_queue),
                    use_container_width=True,
                    hide_index=True
                )


# ==========================================================
# TAB 2 - ALL MEMBERS ANALYSIS
# ==========================================================
with tab2:

    st.header("All Members Analysis")

    st.write(
        "Explore actual cancellation patterns and model-generated "
        "risk predictions across the dataset."
    )

    if members is None:

        st.warning(
            "Dataset file not found. Add gym_members_dataset.csv "
            "beside app.py to use All Members Analysis. "
            "The Member Risk Scorer still works."
        )

    else:

        analysis_data = members.copy()

        # LOAD NEWLY SAVED MEMBERS
        if SAVED_PATH.exists():

            saved_members = pd.read_csv(SAVED_PATH)

            if not saved_members.empty:

                saved_members["member_id"] = (
                    saved_members["member_id"]
                    .astype(str).str.strip().str.upper()
                )

                for column in [
                    "payment_failures",
                    "monthly_visits",
                    "days_since_last_visit",
                    "cancelled"
                ]:
                    saved_members[column] = pd.to_numeric(
                        saved_members[column],
                        errors="coerce"
                    )

                analysis_data = pd.concat(
                    [analysis_data, saved_members],
                    ignore_index=True
                )

        # KEEP MEMBERS WITH VALID INPUT FEATURES
        analysis_data = analysis_data.dropna(
            subset=FEATURES
        ).copy()

        analysis_data["cancelled"] = pd.to_numeric(
            analysis_data["cancelled"],
            errors="coerce"
        )

        # ONLY MEMBERS WITH KNOWN ACTUAL STATUS
        actual_data = analysis_data[
            analysis_data["cancelled"].isin([0, 1])
        ].copy()

        # MODEL PREDICTIONS FOR ALL MEMBERS
        analysis_data["cancellation_probability"] = (
            model.predict_proba(
                analysis_data[FEATURES]
            )[:, 1]
        )

        analysis_data["risk"] = (
            analysis_data["cancellation_probability"].apply(get_risk)
        )

        analysis_data["prediction"] = np.where(
            analysis_data["cancellation_probability"] >= 0.50,
            "Likely to Cancel",
            "Not Likely to Cancel"
        )

        analysis_data["recommended_offer"] = (
            analysis_data["risk"].apply(get_offer)
        )

        # MEMBERSHIP OVERVIEW
        st.divider()

        st.subheader("Membership Overview")

        total_members = len(analysis_data)

        actual_cancellations = int(
            (actual_data["cancelled"] == 1).sum()
        )

        high_risk_members = int(
            (analysis_data["risk"] == "High").sum()
        )

        predicted_cancellations = int(
            (analysis_data["prediction"] == "Likely to Cancel").sum()
        )

        k1, k2, k3, k4 = st.columns(4, gap="medium")

        with k1:
            metric_card("Total Members", total_members)

        with k2:
            metric_card("Actual Cancellations", actual_cancellations)

        with k3:
            metric_card("High-Risk Members", high_risk_members)

        with k4:
            metric_card(
                "Predicted Cancellations",
                predicted_cancellations
            )

        st.caption(
            "Actual cancellations include only members with known cancellation labels."
        )

        # GRAPH 1 AND GRAPH 2
        st.divider()

        st.subheader("Cancellation Analysis")

        left, right = st.columns(2, gap="large")

        # GRAPH 1 - ACTUAL CANCELLATION
        with left:

            st.markdown("#### 1. Actual Cancellation")

            st.caption(
                "Original cancellation labels in the dataset."
            )

            actual_counts = (
                actual_data["cancelled"]
                .map({
                    0: "Not Cancelled",
                    1: "Cancelled"
                })
                .value_counts()
                .reindex(
                    ["Not Cancelled", "Cancelled"],
                    fill_value=0
                )
            )

            fig1, ax1 = plt.subplots(figsize=(5.0, 3.0))

            bars1 = ax1.bar(
                actual_counts.index,
                actual_counts.values,
                width=0.55
            )

            ax1.set_title(
                "Actual Member Cancellation",
                fontsize=11,
                fontweight="bold",
                pad=9
            )

            ax1.set_xlabel(
                "Member Status",
                fontsize=9,
                labelpad=6
            )

            ax1.set_ylabel(
                "Number of Members",
                fontsize=9,
                labelpad=6
            )

            ax1.bar_label(
                bars1,
                padding=3,
                fontsize=8
            )

            style_axis(ax1)

            fig1.tight_layout(pad=1.2)

            st.pyplot(
                fig1,
                use_container_width=False,
                clear_figure=True
            )

            plt.close(fig1)

        # GRAPH 2 - PREDICTED RISK
        with right:

            st.markdown("#### 2. AI-Predicted Risk")

            st.caption(
                "Risk categories generated by the ML model."
            )

            risk_counts = (
                analysis_data["risk"]
                .value_counts()
                .reindex(
                    ["Low", "Medium", "High"],
                    fill_value=0
                )
            )

            fig2, ax2 = plt.subplots(figsize=(5.0, 3.0))

            bars2 = ax2.bar(
                risk_counts.index,
                risk_counts.values,
                width=0.55
            )

            ax2.set_title(
                "AI-Predicted Member Risk",
                fontsize=11,
                fontweight="bold",
                pad=9
            )

            ax2.set_xlabel(
                "Risk Category",
                fontsize=9,
                labelpad=6
            )

            ax2.set_ylabel(
                "Number of Members",
                fontsize=9,
                labelpad=6
            )

            ax2.bar_label(
                bars2,
                padding=3,
                fontsize=8
            )

            style_axis(ax2)

            fig2.tight_layout(pad=1.2)

            st.pyplot(
                fig2,
                use_container_width=False,
                clear_figure=True
            )

            plt.close(fig2)

        # GRAPH 3 - CANCELLATION BY MEMBERSHIP PLAN
        st.divider()

        st.markdown(
            "#### 3. Cancellation by Membership Plan"
        )

        st.caption(
            "Compares actual cancelled and not-cancelled "
            "members in each plan."
        )

        plan_order = [
            plan for plan in PLAN_OPTIONS
            if plan in actual_data["plan_type"].unique()
        ]

        plan_counts = pd.crosstab(
            actual_data["plan_type"],
            actual_data["cancelled"]
        ).reindex(
            index=plan_order,
            columns=[0, 1],
            fill_value=0
        )

        fig3, ax3 = plt.subplots(figsize=(7.0, 3.5))

        x = np.arange(len(plan_counts.index))

        bar_width = 0.32

        bars_not = ax3.bar(
            x - bar_width / 2,
            plan_counts[0],
            bar_width,
            label="Not Cancelled"
        )

        bars_yes = ax3.bar(
            x + bar_width / 2,
            plan_counts[1],
            bar_width,
            label="Cancelled"
        )

        ax3.set_title(
            "Cancellation by Membership Plan",
            fontsize=12,
            fontweight="bold",
            pad=10
        )

        ax3.set_xlabel(
            "Membership Plan",
            fontsize=9,
            labelpad=6
        )

        ax3.set_ylabel(
            "Number of Members",
            fontsize=9,
            labelpad=6
        )

        ax3.set_xticks(x)

        ax3.set_xticklabels(plan_counts.index)

        ax3.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=2,
            frameon=False,
            fontsize=8
        )

        ax3.bar_label(
            bars_not,
            padding=2,
            fontsize=8
        )

        ax3.bar_label(
            bars_yes,
            padding=2,
            fontsize=8
        )

        style_axis(ax3)

        fig3.tight_layout(pad=1.4)

        chart_left, chart_center, chart_right = st.columns(
            [1, 2, 1]
        )

        with chart_center:

            st.pyplot(
                fig3,
                use_container_width=True,
                clear_figure=True
            )

        plt.close(fig3)

        # ALL MEMBER PREDICTIONS TABLE
        st.divider()

        st.subheader("4. All Member Predictions")

        st.write(
            "Search for a member or filter the table by risk category."
        )

        search_col, filter_col = st.columns(
            [2, 1],
            gap="medium"
        )

        with search_col:

            search_text = st.text_input(
                "Search Member ID",
                placeholder="Example: M009",
                key="analysis_search"
            )

        with filter_col:

            risk_filter = st.selectbox(
                "Filter by Risk",
                ["All", "Low", "Medium", "High"],
                key="analysis_risk_filter"
            )

        filtered_data = analysis_data.copy()

        if search_text.strip():

            filtered_data = filtered_data[
                filtered_data["member_id"]
                .astype(str)
                .str.contains(
                    search_text.strip(),
                    case=False,
                    na=False
                )
            ]

        if risk_filter != "All":

            filtered_data = filtered_data[
                filtered_data["risk"] == risk_filter
            ]

        display_data = pd.DataFrame({

            "Member ID": filtered_data["member_id"],

            "Membership Plan": filtered_data["plan_type"],

            "Monthly Visits": (
                filtered_data["monthly_visits"].astype(int)
            ),

            "Payment Failures": (
                filtered_data["payment_failures"].astype(int)
            ),

            "Days Since Last Visit": (
                filtered_data["days_since_last_visit"].astype(int)
            ),

            "Cancellation Probability": (
                (
                    filtered_data["cancellation_probability"] * 100
                ).round(1).astype(str) + "%"
            ),

            "Risk": filtered_data["risk"],

            "Prediction": filtered_data["prediction"],

            "Recommended Offer": (
                filtered_data["recommended_offer"]
            )
        })

        st.caption(
            f"Showing {len(display_data)} of {total_members} members"
        )

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True,
            height=420
        )

        # DOWNLOAD MEMBER ANALYSIS
        st.divider()

        st.subheader("5. Download Member Analysis")

        full_export = analysis_data[[

            "member_id",
            "plan_type",
            "monthly_visits",
            "payment_failures",
            "days_since_last_visit",
            "cancellation_probability",
            "risk",
            "prediction",
            "recommended_offer"

        ]].rename(columns={

            "member_id": "Member ID",

            "plan_type": "Membership Plan",

            "monthly_visits": "Monthly Visits",

            "payment_failures": "Payment Failures",

            "days_since_last_visit": "Days Since Last Visit",

            "cancellation_probability": "Cancellation Probability",

            "risk": "Risk",

            "prediction": "Prediction",

            "recommended_offer": "Recommended Offer"
        })

        st.download_button(

            "Download All Member Predictions (CSV)",

            data=full_export.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="gym_member_predictions.csv",

            mime="text/csv",

            use_container_width=True
        )


# ==========================================================
# FOOTER
# ==========================================================
st.divider()

st.caption(
    "Gym Retention AI | Machine Learning Based Cancellation Prediction"
)
