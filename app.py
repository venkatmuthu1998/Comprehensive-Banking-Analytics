import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Banking Analytics App",
    layout="wide"
)

st.title("🏦 Banking Analytics Dashboard")
st.write("Customer Segmentation, Credit Risk Assessment & EMI Prediction")

# -----------------------------
# Load Artifacts
# -----------------------------
@st.cache_resource
def load_models():

    pipeline = joblib.load("S:\VS CODE\cluster_pipeline.pkl")
    clf = joblib.load("S:\VS CODE\Banking_RandomForestClassifier.joblib")
    reg = joblib.load("S:\VS CODE\Banking_RandomForestRegressor.joblib")

    return  pipeline,clf, reg


pipeline, clf, reg = load_models()

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Customer Information")

age = st.sidebar.number_input("Age", 18, 100, 30)
annual_income = st.sidebar.number_input("Annual Income", 10000, 10000000, 500000)
monthly_salary = st.sidebar.number_input("Monthly Inhand Salary", 1000, 500000, 40000)

num_bank_accounts = st.sidebar.number_input("No. of Bank Accounts", 0, 20, 3)
num_credit_card = st.sidebar.number_input("No. of Credit Cards", 0, 20, 2)
interest_rate = st.sidebar.slider("Interest Rate (%)", 0, 50, 10)

num_loan = st.sidebar.number_input("No. of Loans", 0, 20, 1)
delay_due = st.sidebar.number_input("Delay from Due Date (days)", 0, 100, 5)
delayed_payment = st.sidebar.number_input("No. of Delayed Payments", 0, 50, 2)

credit_mix = st.sidebar.selectbox("Credit Mix", ["Bad", "Standard", "Good"])
outstanding_debt = st.sidebar.number_input("Outstanding Debt", 0.0, 10000000.0, 200000.0)

credit_history = st.sidebar.number_input("Credit History Age (months)", 0, 500, 120)
monthly_balance = st.sidebar.number_input("Monthly Balance", -100000.0, 1000000.0, 50000.0)

payment_min = st.sidebar.selectbox("Payment of Min Amount", ["No", "Yes"])
payment_behaviour = st.sidebar.selectbox(
    "Payment Behaviour",
    ["Low_spent_Small_value_payments",
     "Low_spent_Medium_value_payments",
     "High_spent_Large_value_payments"]
)

total_emi = st.sidebar.number_input("Total EMI per Month", 0.0, 500000.0, 15000.0)
amount_invested = st.sidebar.number_input("Amount Invested Monthly", 0.0, 500000.0, 10000.0)
credit_util_ratio = st.sidebar.slider("Credit Utilization Ratio", 0.0, 100.0, 30.0)
credit_inquiries = st.sidebar.number_input("Credit Inquiries", 0, 50, 3)
changed_credit_limit = st.sidebar.number_input("Changed Credit Limit", -100000, 100000, 5000)

# -----------------------------
# Preprocess Input
# -----------------------------
input_dict = {
    "Age": age,
    "Annual_Income": annual_income,
    "Monthly_Inhand_Salary": monthly_salary,
    "Num_Bank_Accounts": num_bank_accounts,
    "Num_Credit_Card": num_credit_card,
    "Interest_Rate": interest_rate,
    "Num_of_Loan": num_loan,
    "Delay_from_due_date": delay_due,
    "Num_of_Delayed_Payment": delayed_payment,
    "Changed_Credit_Limit": changed_credit_limit,
    "Num_Credit_Inquiries": credit_inquiries,
    "Credit_Mix": credit_mix,
    "Outstanding_Debt": outstanding_debt,
    "Credit_Utilization_Ratio": credit_util_ratio,
    "Credit_History_Age": credit_history,
    "Payment_of_Min_Amount": payment_min,
    "Total_EMI_per_month": total_emi,
    "Amount_invested_monthly": amount_invested,
    "Payment_Behaviour": payment_behaviour,
    "Monthly_Balance": monthly_balance
}

input_df = pd.DataFrame([input_dict])
cluster = pipeline.predict(input_df)[0]

# -----------------------------
# Predictions
# -----------------------------
st.subheader("🔍 Predictions")

col1, col2, col3 = st.columns(3)

# ---- Clustering
cluster = pipeline.predict(input_df)[0]
cluster_map = {
    0: "Cluster 1",
    1: "Cluster 2",
    2: "Cluster 3",
    3: "Cluster 4"
}

col1.metric("Customer Segment", cluster_map.get(cluster))

# ---- Credit Score Classification
clf_features = np.array([[
    annual_income, monthly_salary, num_bank_accounts, num_credit_card,
    interest_rate, num_loan, delay_due, delayed_payment,
    {"Bad": 0, "Standard": 1, "Good": 2}[credit_mix],
    outstanding_debt, credit_history, monthly_balance
]])

credit_score = clf.predict(clf_features)[0]
col2.metric("Predicted Credit Score", credit_score)

# ---- EMI Regression
emi_pred = reg.predict(clf_features)[0]
col3.metric("Predicted EMI", f"₹ {emi_pred:,.2f}")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.write("⚠️ Model predictions are for analytical purposes only.")
