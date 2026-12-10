import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime
from google import genai
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Smart Loan Approval Predictor", page_icon="🏦", layout="wide")

# 1. Google AI Studio Setup
try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    API_KEY = "YOUR_LOCAL_API_KEY" 
client = genai.Client(api_key=API_KEY)

# 2. Train ML Model Directly (Fixes Pickle Version Mismatch)
@st.cache_resource
def load_and_train_model():
    df = pd.read_csv('loan_data.csv')
    df['Employment_Status'] = df['Employment_Status'].map({'Salaried': 1, 'Self-Employed': 0})
    df['Education'] = df['Education'].map({'Graduate': 1, 'Not Graduate': 0})
    df['Loan_Status'] = df['Loan_Status'].map({'Approved': 1, 'Rejected': 0})

    X = df[['ApplicantIncome', 'LoanAmount', 'Credit_Score', 'Employment_Status', 'Education']]
    y = df['Loan_Status']

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

model = load_and_train_model()

if 'history' not in st.session_state:
    st.session_state.history = []

SAMPLE_PROFILES = {
    "Custom Input": {"name": "", "income": 60000, "loan": 300000, "score": 740, "emp": "Salaried", "edu": "Graduate", "rate": 9.5, "tenure": 3, "existing_emi": 5000},
    "Strong Applicant (High Approval)": {"name": "Arjun Kumar", "income": 110000, "loan": 400000, "score": 810, "emp": "Salaried", "edu": "Graduate", "rate": 8.5, "tenure": 5, "existing_emi": 0},
    "Borderline Applicant (Moderate Risk)": {"name": "Priya Nair", "income": 45000, "loan": 500000, "score": 665, "emp": "Self-Employed", "edu": "Graduate", "rate": 11.0, "tenure": 4, "existing_emi": 8000},
    "High Risk Applicant (Likely Rejected)": {"name": "Karthik R", "income": 25000, "loan": 800000, "score": 520, "emp": "Self-Employed", "edu": "Not Graduate", "rate": 13.5, "tenure": 5, "existing_emi": 10000}
}

def calculate_emi(principal, annual_rate, years):
    r = (annual_rate / 12) / 100
    n = years * 12
    if r == 0:
        return principal / n
    return principal * r * ((1 + r) ** n) / (((1 + r) ** n) - 1)

def predict_loan(income, loan_amount, credit_score, employment, education):
    emp_val = 1 if employment == "Salaried" else 0
    edu_val = 1 if education == "Graduate" else 0
    features = pd.DataFrame([[income, loan_amount, credit_score, emp_val, edu_val]], 
                            columns=['ApplicantIncome', 'LoanAmount', 'Credit_Score', 'Employment_Status', 'Education'])
    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1] * 100
    status = "Eligible (Approved)" if pred == 1 else "Not Eligible (Rejected)"
    return status, round(prob, 1)

# Sidebar: Sample Profiles & History
st.sidebar.header("⚡ Quick Demo Profiles")
selected_profile = st.sidebar.selectbox("Load a Sample Applicant:", list(SAMPLE_PROFILES.keys()))
defaults = SAMPLE_PROFILES[selected_profile]

st.sidebar.divider()
st.sidebar.header("📜 Session Prediction History")
if st.sidebar.button("Clear History"):
    st.session_state.history = []

if st.session_state.history:
    hist_df = pd.DataFrame(st.session_state.history)
    st.sidebar.dataframe(hist_df[["Time", "Name", "Status", "Probability"]], hide_index=True)
else:
    st.sidebar.info("No predictions checked in this session yet.")

# Main App UI
st.title("🏦 Smart Loan Approval & Affordability Advisor")
st.write("Complete applicant details below to evaluate loan eligibility, repayment burden, and AI insights.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1️⃣ Applicant & Loan Details")
    applicant_name = st.text_input("Applicant Full Name *", value=defaults["name"], placeholder="Enter applicant name")
    income = st.number_input("Monthly Income (INR) *", min_value=0, value=defaults["income"], step=5000)
    loan_amount = st.number_input("Requested Loan Amount (INR) *", min_value=0, value=defaults["loan"], step=25000)
    credit_score = st.slider("CIBIL / Credit Score *", 300, 850, defaults["score"])
    employment = st.selectbox("Employment Status *", ["Select...", "Salaried", "Self-Employed"], index=1 if defaults["emp"]=="Salaried" else 2)
    education = st.selectbox("Education Level *", ["Select...", "Graduate", "Not Graduate"], index=1 if defaults["edu"]=="Graduate" else 2)

with col2:
    st.subheader("2️⃣ EMI & Affordability Inputs")
    interest_rate = st.number_input("Annual Interest Rate (%)", min_value=1.0, max_value=30.0, value=float(defaults["rate"]), step=0.5)
    tenure_years = st.slider("Loan Tenure (Years)", 1, 30, defaults["tenure"])
    existing_emi = st.number_input("Existing Monthly EMIs (INR)", min_value=0, value=defaults["existing_emi"], step=1000)

    if loan_amount > 0 and income > 0:
        est_emi = calculate_emi(loan_amount, interest_rate, tenure_years)
        total_emi = est_emi + existing_emi
        burden_pct = (total_emi / income) * 100

        st.metric("Estimated New Monthly EMI", f"INR {est_emi:,.0f}")
        st.metric("Total Monthly Repayment Burden (New + Existing EMI)", f"{burden_pct:.1f}% of Income")
        if burden_pct > 50:
            st.warning("⚠️ High Debt Burden: Total EMIs exceed 50% of monthly income.")
        else:
            st.success("✅ Healthy Debt Burden: Total EMIs are within 50% of monthly income.")
st.divider()

if st.button("🔍 Evaluate Loan Eligibility", type="primary"):
    missing_fields = []
    if not applicant_name.strip():
        missing_fields.append("Applicant Full Name")
    if income <= 0:
        missing_fields.append("Monthly Income (must be > 0)")
    if loan_amount <= 0:
        missing_fields.append("Requested Loan Amount (must be > 0)")
    if employment == "Select...":
        missing_fields.append("Employment Status")
    if education == "Select...":
        missing_fields.append("Education Level")

    if missing_fields:
        st.error(f"🚨 Missing Information! Please fill out: **{', '.join(missing_fields)}** before running prediction.")
    else:
        status, prob = predict_loan(income, loan_amount, credit_score, employment, education)
        est_emi = calculate_emi(loan_amount, interest_rate, tenure_years)
        burden_pct = ((est_emi + existing_emi) / income) * 100

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            if "Eligible" in status and "Not" not in status:
                st.success(f"### 🎉 Result: {status}")
            else:
                st.error(f"### ❌ Result: {status}")
        with res_col2:
            st.info(f"### 📊 Approval Probability: **{prob}%**")
            st.progress(int(prob))

        st.subheader("💡 Reason for Prediction")
        st.write(f"- **Credit Score ({credit_score}):** {'Strong score (650+) positively supports approval.' if credit_score >= 650 else 'Below 650 threshold, which increases lending risk.'}")
        st.write(f"- **Income vs Loan Ratio:** Annual income is INR {income*12:,.0f} against a loan of INR {loan_amount:,.0f} ({'Healthy ratio' if income*12 >= loan_amount*0.4 else 'Loan amount is high relative to income'}).")
        st.write(f"- **Employment & Profile:** {employment} applicant ({education}) with {burden_pct:.1f}% total EMI burden.")

        ai_summary = ""
        with st.spinner("Generating Google AI Financial Advisor insights..."):
            try:
                prompt = f"""
                Applicant: {applicant_name}, Monthly Income: INR {income}, Loan Amount: INR {loan_amount}, 
                Credit Score: {credit_score}, Employment: {employment}, Education: {education},
                Estimated EMI: INR {est_emi:.0f}, Total EMI Burden: {burden_pct:.1f}%.
                ML Prediction: {status} (Probability: {prob}%).
                In 3 concise bullet points in plain English, explain how their income, credit score, loan amount, and employment affected this result, and give 1 actionable improvement tip.
                """
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )
                ai_summary = response.text
                st.subheader("🤖 Google AI Financial Advisor")
                st.write(ai_summary)
            except Exception as e:
                st.warning(f"AI Advisor unavailable right now: {e}")

        record = {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Name": applicant_name,
            "Income": income,
            "Loan": loan_amount,
            "Credit Score": credit_score,
            "Status": status,
            "Probability": f"{prob}%",
            "Est EMI": f"INR {est_emi:,.0f}",
            "Burden": f"{burden_pct:.1f}%"
        }
        st.session_state.history.append(record)

        st.subheader("📥 Download Prediction Summary")
        dl_col1, dl_col2 = st.columns(2)
        csv_data = pd.DataFrame([record]).to_csv(index=False).encode('utf-8')
        with dl_col1:
            st.download_button("📄 Download as CSV", data=csv_data, file_name=f"{applicant_name}_loan_report.csv", mime="text/csv")
        
        report_txt = "\n".join([f"{k}: {v}" for k, v in record.items()]) + f"\n\nAI Financial Advisor:\n{ai_summary}"
        with dl_col2:
            st.download_button("📑 Download Summary Report (.txt)", data=report_txt, file_name=f"{applicant_name}_loan_report.txt", mime="text/plain")

st.divider()

st.subheader("🎛️ Interactive What-If Analysis Simulator")
st.write("Adjust Credit Score or Monthly Income below to see how your loan eligibility changes in real time:")

wf_col1, wf_col2, wf_col3 = st.columns(3)
with wf_col1:
    wf_income = st.number_input("What-If Monthly Income (INR)", min_value=5000, value=max(5000, income), step=5000, key="wf_inc")
with wf_col2:
    wf_score = st.slider("What-If CIBIL / Credit Score", 300, 850, credit_score, key="wf_score")
with wf_col3:
    wf_emp = employment if employment != "Select..." else "Salaried"
    wf_edu = education if education != "Select..." else "Graduate"
    wf_loan = loan_amount if loan_amount > 0 else 300000
    wf_status, wf_prob = predict_loan(wf_income, wf_loan, wf_score, wf_emp, wf_edu)
    st.metric("Simulated Outcome", wf_status, f"{wf_prob}% Approval Probability")
