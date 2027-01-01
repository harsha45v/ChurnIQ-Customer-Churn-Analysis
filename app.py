
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ==========================================================
# CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent

# ==========================================================
# DESIGN SYSTEM
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0B1220;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background: #111C2E;
}

[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 8px 5px;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #F8FAFC;
    margin-bottom: 4px;
}

.subtitle {
    color: #CBD5E1;
    font-size: 14px;
    margin-bottom: 25px;
}

.metric-card {
    background: #111C2E;
    padding: 20px;
    border: 1px solid #334155;
    border-radius: 14px;
    min-height: 120px;
}

.metric-label {
    font-size: 12px;
    color: #CBD5E1;
    font-weight: 600;
}

.metric-value {
    font-size: 28px;
    color: #FFFFFF;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    font-size: 11px;
    color: #CBD5E1;
    margin-top: 5px;
}

.insight-card {
    background: #111C2E;
    border: 1px solid #334155;
    border-left: 4px solid #2DD4BF;
    padding: 17px;
    border-radius: 10px;
    margin-bottom: 12px;
}

.section-heading {
    font-size: 20px;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 20px;
}

div[data-testid="stMetric"] {
    background: #111C2E;
    padding: 15px;
    border: 1px solid #334155;
    border-radius: 12px;
}

.stButton button {
    background: #14B8A6;
    color: #042F2E;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

.stButton button:hover {
    background: #2DD4BF;
    color: #042F2E;
}

hr {
    border-color: #334155;
}

/* Keep controls readable regardless of the host light/dark theme. */
[data-testid="stAppViewContainer"] {
    background: #0B1220;
    color: #F8FAFC;
}

[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4 {
    color: #F8FAFC;
}

[data-testid="stAppViewContainer"] input,
[data-testid="stAppViewContainer"] textarea,
[data-testid="stAppViewContainer"] [data-baseweb="select"] > div,
[data-testid="stAppViewContainer"] [data-baseweb="input"] > div {
    background-color: #172338;
    color: #F8FAFC;
    border-color: #64748B;
}

[data-testid="stDataFrame"] {
    border: 1px solid #334155;
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# LOAD PROJECT FILES
# ==========================================================

@st.cache_resource
def load_model():
    artifact = joblib.load(
        BASE / "models" / "customer_churn_model.pkl"
    )
    return artifact["model"], float(artifact["threshold"])

@st.cache_data
def load_data():
    return pd.read_csv(
        BASE / "data" / "processed" /
        "customer_churn_cleaned.csv"
    )

try:
    model, threshold = load_model()
    df = load_data()
except Exception as e:
    st.error(f"Unable to load model or dataset: {e}")
    st.stop()

# ==========================================================
# DERIVED DATA
# ==========================================================

total = len(df)
churned = int((df["Churn"] == "Yes").sum())
retained = int((df["Churn"] == "No").sum())
churn_rate = churned / total * 100

avg_monthly = df["MonthlyCharges"].mean()
avg_tenure = df["tenure"].mean()

contract_churn = (
    df.groupby("Contract")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

payment_churn = (
    df.groupby("PaymentMethod")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
    .sort_values(ascending=False)
)

tenure_bins = [-1, 12, 24, 48, 72]
tenure_labels = [
    "0–12 months",
    "13–24 months",
    "25–48 months",
    "49–72 months"
]

df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=tenure_bins,
    labels=tenure_labels
)

tenure_churn = (
    df.groupby("TenureGroup", observed=False)["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:
    st.markdown("## ◈ ChurnIQ")
    st.caption("CUSTOMER INTELLIGENCE PLATFORM")
    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Executive Overview",
            "Customer Analytics",
            "Prediction Studio",
            "Model Intelligence",
            "Business Strategy"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.caption("PROJECT INFORMATION")
    st.write("IBM Telco Customer Dataset")
    st.write("7,043 customer records")
    st.write("Logistic Regression")
    st.write(f"Threshold: {threshold:.4f}")

    st.divider()
    st.caption("CUSTOMER CHURN ANALYSIS PROJECT")
    st.caption("Python · Machine Learning · SQL")

# ==========================================================
# REUSABLE PAGE HEADER
# ==========================================================

def page_header(title, description):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )

def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)

# ==========================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ==========================================================

if page == "Executive Overview":

    page_header(
        "Executive Overview",
        "A consolidated view of customer retention, churn behaviour and business performance."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL CUSTOMERS", f"{total:,}", "Customers in the dataset")

    with c2:
        metric_card("CHURNED CUSTOMERS", f"{churned:,}", "Customers who left")

    with c3:
        metric_card("RETAINED CUSTOMERS", f"{retained:,}", "Customers who stayed")

    with c4:
        metric_card("CHURN RATE", f"{churn_rate:.2f}%", "Overall observed churn proportion")

    st.markdown('<div class="section-heading">Customer distribution</div>',
                unsafe_allow_html=True)

    left, right = st.columns([1, 1.5])

    with left:
        fig = go.Figure(
            go.Pie(
                labels=["Retained", "Churned"],
                values=[retained, churned],
                hole=0.65,
                marker_colors=["#159D91", "#E66A65"],
                textinfo="label+percent"
            )
        )
        fig.update_layout(
            title="Customer retention mix",
            height=350,
            margin=dict(t=50, b=10, l=10, r=10)
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        monthly_churn = (
            df.groupby("Churn")["MonthlyCharges"]
            .mean()
            .reindex(["No", "Yes"])
            .reset_index()
        )
        monthly_churn["Churn"] = monthly_churn["Churn"].map(
            {"No": "Retained", "Yes": "Churned"}
        )

        fig = px.bar(
            monthly_churn,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            color_discrete_map={
                "Retained": "#159D91",
                "Churned": "#E66A65"
            },
            title="Average monthly charges by customer outcome",
            text_auto=".2f"
        )
        fig.update_layout(
            height=350,
            showlegend=False,
            xaxis_title="Customer outcome",
            yaxis_title="Average monthly charges"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-heading">Key business observations</div>',
                unsafe_allow_html=True)

    highest_contract = contract_churn.idxmax()
    highest_payment = payment_churn.idxmax()
    shortest_tenure = tenure_churn.idxmax()

    st.markdown(f"""
    <div class="insight-card">
        <b>Contract behaviour</b><br>
        {highest_contract} customers show the highest observed
        contract-level churn rate of {contract_churn.max():.2f}%.
    </div>
    <div class="insight-card">
        <b>Payment behaviour</b><br>
        {highest_payment} customers have the highest observed
        payment-method churn rate of {payment_churn.max():.2f}%.
    </div>
    <div class="insight-card">
        <b>Customer tenure</b><br>
        The {shortest_tenure} tenure group has the highest
        observed churn rate of {tenure_churn.max():.2f}%.
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "These are descriptive associations in the historical dataset. "
        "They do not establish that a particular contract or payment method causes churn."
    )

# ==========================================================
# PAGE 2: CUSTOMER ANALYTICS
# ==========================================================

elif page == "Customer Analytics":

    page_header(
        "Customer Behaviour Analytics",
        "Explore which customer characteristics are associated with churn."
    )

    tab1, tab2, tab3 = st.tabs([
        "Contract analysis",
        "Payment analysis",
        "Tenure analysis"
    ])

    with tab1:
        contract_plot = contract_churn.rename("Churn Rate").reset_index()

        fig = px.bar(
            contract_plot,
            x="Contract",
            y="Churn Rate",
            color="Churn Rate",
            color_continuous_scale=["#B7E4DF", "#147D78"],
            text_auto=".2f",
            title="Churn rate by contract type"
        )
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            contract_plot.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("""
        **How to interpret this chart**

        The percentage represents the proportion of customers within
        each contract category who churned. It is not the percentage
        of all churned customers belonging to that category.
        """)

    with tab2:
        payment_plot = payment_churn.rename("Churn Rate").reset_index()

        fig = px.bar(
            payment_plot,
            x="PaymentMethod",
            y="Churn Rate",
            color="Churn Rate",
            color_continuous_scale=["#B7E4DF", "#147D78"],
            text_auto=".2f",
            title="Churn rate by payment method"
        )
        fig.update_layout(
            height=420,
            xaxis_title="Payment method",
            yaxis_title="Churn rate (%)"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            payment_plot.round(2),
            use_container_width=True,
            hide_index=True
        )

    with tab3:
        tenure_plot = tenure_churn.rename("Churn Rate").reset_index()

        fig = px.bar(
            tenure_plot,
            x="TenureGroup",
            y="Churn Rate",
            color="Churn Rate",
            color_continuous_scale=["#B7E4DF", "#147D78"],
            text_auto=".2f",
            title="Churn rate across customer tenure groups"
        )
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        **Business interpretation**

        Comparing tenure groups helps identify whether newer
        customers have a different churn profile from long-standing
        customers. The pattern is descriptive, not causal.
        """)

    st.divider()

    st.subheader("Explore individual customer segments")

    selected_contract = st.selectbox(
        "Filter by contract",
        ["All"] + sorted(df["Contract"].unique().tolist())
    )

    selected_churn = st.selectbox(
        "Customer outcome",
        ["All", "Yes", "No"]
    )

    filtered = df.copy()

    if selected_contract != "All":
        filtered = filtered[
            filtered["Contract"] == selected_contract
        ]

    if selected_churn != "All":
        filtered = filtered[
            filtered["Churn"] == selected_churn
        ]

    st.caption(f"{len(filtered):,} matching customers")

    st.dataframe(
        filtered.drop(columns=["TenureGroup"], errors="ignore").head(100),
        use_container_width=True,
        hide_index=True
    )

# ==========================================================
# PAGE 3: PREDICTION STUDIO
# ==========================================================

elif page == "Prediction Studio":

    page_header(
        "Customer Churn Prediction Studio",
        "Estimate an individual customer's churn probability using the trained machine-learning pipeline."
    )

    st.info(
        "Enter the customer's service, contract and billing information. "
        "The model returns an estimated probability, not a guaranteed outcome."
    )

    with st.form("prediction_form"):

        st.subheader("01 · Customer profile")

        a, b, c = st.columns(3)

        with a:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1])
            partner = st.selectbox("Has partner", ["Yes", "No"])

        with b:
            dependents = st.selectbox("Has dependents", ["Yes", "No"])
            tenure = st.slider("Tenure in months", 0, 72, 12)
            phone = st.selectbox("Phone service", ["Yes", "No"])

        with c:
            multiple = st.selectbox(
                "Multiple lines",
                ["Yes", "No", "No phone service"]
            )
            paperless = st.selectbox(
                "Paperless billing", ["Yes", "No"]
            )

        st.divider()
        st.subheader("02 · Internet and additional services")

        a, b, c = st.columns(3)

        with a:
            internet = st.selectbox(
                "Internet service",
                ["DSL", "Fiber optic", "No"]
            )
            security = st.selectbox(
                "Online security",
                ["Yes", "No", "No internet service"]
            )

        with b:
            backup = st.selectbox(
                "Online backup",
                ["Yes", "No", "No internet service"]
            )
            protection = st.selectbox(
                "Device protection",
                ["Yes", "No", "No internet service"]
            )

        with c:
            support = st.selectbox(
                "Tech support",
                ["Yes", "No", "No internet service"]
            )
            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

        movies = st.selectbox(
            "Streaming movies",
            ["Yes", "No", "No internet service"]
        )

        st.divider()
        st.subheader("03 · Contract and billing")

        a, b = st.columns(2)

        with a:
            contract = st.selectbox(
                "Contract type",
                ["Month-to-month", "One year", "Two year"]
            )
            payment = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        with b:
            monthly = st.number_input(
                "Monthly charges ($)",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )
            total_charges = st.number_input(
                "Total charges ($)",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Analyse churn risk",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total_charges
        }])

        probability = float(model.predict_proba(customer)[0, 1])
        prediction = probability >= threshold

        st.divider()
        st.subheader("Prediction assessment")

        x, y = st.columns([1, 1])

        with x:
            st.metric(
                "Estimated churn probability",
                f"{probability * 100:.1f}%"
            )
            st.progress(probability)

        with y:
            st.metric(
                "Decision threshold",
                f"{threshold * 100:.1f}%"
            )
            if prediction:
                st.error("Predicted outcome: Churn")
            else:
                st.success("Predicted outcome: No churn")

        if prediction:
            st.warning(
                "Retention attention recommended. Consider reviewing "
                "the customer's contract, service experience and billing concerns."
            )
        else:
            st.success(
                "The model classifies this customer below the churn threshold. "
                "Continue normal customer engagement."
            )

        st.caption(
            "This probability is a model estimate, not a calibrated guarantee "
            "of the customer's future behaviour."
        )

        with st.expander("View submitted customer information"):
            st.dataframe(customer, use_container_width=True)

# ==========================================================
# PAGE 4: MODEL INTELLIGENCE
# ==========================================================

elif page == "Model Intelligence":

    page_header(
        "Model Intelligence",
        "Understand the performance and behaviour of the final churn prediction model."
    )

    st.subheader("Held-out test performance")

    metrics = [
    ("Accuracy", "76.44%"),
    ("Precision", "54.36%"),
    ("Recall", "70.05%"),
    ("F1 Score", "61.25%")
]

    cols = st.columns(4)

    for col, (name, value) in zip(cols, metrics):
        with col:
            metric_card(name.upper(), value, "Final test evaluation")

    st.divider()

    st.subheader("Confusion matrix")

    cm = np.array([
        [815, 220],
        [112, 262]
    ])

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted: No churn", "Predicted: Churn"],
            y=["Actual: No churn", "Actual: Churn"],
            colorscale="Teal",
            text=cm,
            texttemplate="%{text}",
            showscale=False
        )
    )

    fig.update_layout(
        height=390,
        title="Actual vs predicted customer outcomes"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **What these results mean**

    - True negatives (815): Customers correctly predicted to stay.
    - False positives (220): Customers predicted to churn who stayed.
    - False negatives (112): Customers who churned but were missed.
    - True positives (262): Customers correctly predicted to churn.

    Recall measures the proportion of actual churners identified.
    Precision measures the proportion of predicted churners who actually churned.
    """)

    st.divider()
    st.subheader("Feature influence")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_[0]

    importance = pd.DataFrame({
        "Feature": names,
        "Coefficient": coefficients,
        "Absolute importance": np.abs(coefficients)
    }).sort_values(
        "Absolute importance",
        ascending=False
    ).head(15)

    importance = importance.sort_values("Absolute importance")

    fig = px.bar(
        importance,
        x="Absolute importance",
        y="Feature",
        color="Coefficient",
        color_continuous_scale="RdBu",
        color_continuous_midpoint=0,
        orientation="h",
        title="Top 15 Logistic Regression coefficients"
    )

    fig.update_layout(height=550)
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Positive coefficients increase predicted churn log-odds; "
        "negative coefficients decrease them, conditional on the other features. "
        "This is not a causal analysis."
    )

    st.info(
        f"Final decision threshold: {threshold:.4f}. "
        "The threshold was selected using validation data."
    )

# ==========================================================
# PAGE 5: BUSINESS STRATEGY
# ==========================================================

elif page == "Business Strategy":

    page_header(
        "Business Strategy & Recommendations",
        "Translate the observed customer churn patterns into practical retention priorities."
    )

    st.subheader("Priority areas")

    recommendations = [
        {
            "title": "Month-to-month customers",
            "finding": f"Observed churn rate: {contract_churn.get('Month-to-month', 0):.2f}%",
            "action": "Consider suitable longer-term plans, loyalty benefits and proactive renewal conversations."
        },
        {
            "title": "New customers",
            "finding": f"Observed churn rate in the first 12 months: {tenure_churn.iloc[0]:.2f}%",
            "action": "Strengthen onboarding, early service support and first-year customer engagement."
        },
        {
            "title": "Electronic check users",
            "finding": f"Observed churn rate: {payment_churn.get('Electronic check', 0):.2f}%",
            "action": "Investigate payment experience and offer convenient alternative payment options."
        }
    ]

    for item in recommendations:
        st.markdown(f"""
        <div class="insight-card">
            <h4>{item['title']}</h4>
            <b>{item['finding']}</b><br><br>
            <b>Suggested action:</b> {item['action']}
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Model-based retention strategy")

    st.markdown("""
    1. Use the model to identify customers above the selected churn threshold.
    2. Prioritize customers based on estimated risk and potential business value.
    3. Review the customer's service history before contacting them.
    4. Offer relevant support or retention incentives.
    5. Measure actual retention outcomes to assess whether the interventions work.
    """)

    st.warning(
        "These recommendations are hypotheses based on observational data. "
        "Their effectiveness should be tested through controlled retention experiments."
    )

    st.divider()

    st.subheader("Project limitations")

    st.markdown("""
    - Historical IBM Telco data may not represent every telecom business.
    - Model performance is not perfect; some churners are missed.
    - A prediction is not a guarantee of future behaviour.
    - Feature associations do not prove causality.
    - Business interventions have not yet been experimentally validated.
    """)

# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown(
    "<center style='color:#CBD5E1;font-size:12px'>"
    "ChurnIQ · Customer Churn Intelligence Platform · "
    "Built with Python, Streamlit and Scikit-learn"
    "</center>",
    unsafe_allow_html=True
)
