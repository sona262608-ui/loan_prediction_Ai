import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime
from google import genai
from sklearn.ensemble import RandomForestClassifier
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Smart Loan Approval Predictor", page_icon="🏦", layout="wide")

# 1. Google AI Studio Setup
try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    API_KEY = "YOUR_LOCAL_API_KEY" 
client = genai.Client(api_key=API_KEY)

# 2. Train ML Model Directly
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

def calculate_max_loan(monthly_income, existing_emi, annual_rate, years, max_foir=0.50):
    max_allowed_emi = (monthly_income * max_foir) - existing_emi
    if max_allowed_emi <= 0:
        return 0
    r = (annual_rate / 12) / 100
    n = years * 12
    if r == 0:
        return max_allowed_emi * n
    return max_allowed_emi * (((1 + r) ** n) - 1) / (r * ((1 + r) ** n))

def generate_amortization(principal, annual_rate, years):
    r = (annual_rate / 12) / 100
    n = years * 12
    emi = calculate_emi(principal, annual_rate, years)
    balance = principal
    schedule = []
    for month in range(1, n + 1):
        interest = balance * r
        principal_paid = emi - interest
        balance = max(0, balance - principal_paid)
        schedule.append({
            "Month": month,
            "EMI (INR)": round(emi, 2),
            "Principal Paid (INR)": round(principal_paid, 2),
            "Interest Paid (INR)": round(interest, 2),
            "Remaining Balance (INR)": round(balance, 2)
        })
    return pd.DataFrame(schedule)

def predict_loan(income, loan_amount, credit_score, employment, education):
    emp_val = 1 if employment == "Salaried" else 0
    edu_val = 1 if education == "Graduate" else 0
    features = pd.DataFrame([[income, loan_amount, credit_score, emp_val, edu_val]], 
                            columns=['ApplicantIncome', 'LoanAmount', 'Credit_Score', 'Employment_Status', 'Education'])
    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1] * 100
    status = "Eligible (Approved)" if pred == 1 else "Not Eligible (Rejected)"
    return status, round(prob, 1)

# Sidebar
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
st.write("Complete applicant details below to evaluate loan eligibility, FOIR risk, amortization, and AI insights.")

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
    st.subheader("2️⃣ EMI, FOIR Risk & Max Loan Eligibility")
    interest_rate = st.number_input("Annual Interest Rate (%)", min_value=1.0, max_value=30.0, value=float(defaults["rate"]), step=0.5)
    tenure_years = st.slider("Loan Tenure (Years)", 1, 30, defaults["tenure"])
    existing_emi = st.number_input("Existing Monthly EMIs (INR)", min_value=0, value=defaults["existing_emi"], step=1000)

    if loan_amount > 0 and income > 0:
        est_emi = calculate_emi(loan_amount, interest_rate, tenure_years)
        total_emi = est_emi + existing_emi
        foir_pct = (total_emi / income) * 100
        max_loan = calculate_max_loan(income, existing_emi, interest_rate, tenure_years)

        m1, m2 = st.columns(2)
        m1.metric("Estimated New EMI", f"INR {est_emi:,.0f}")
        m2.metric("Max Eligible Loan (50% FOIR)", f"INR {max_loan:,.0f}")

        if foir_pct <= 40:
            st.success(f"🟢 **Low FOIR Risk ({foir_pct:.1f}%):** Healthy repayment capacity (<= 40% of income).")
        elif foir_pct <= 55:
            st.warning(f"🟡 **Moderate FOIR Risk ({foir_pct:.1f}%):** Borderline debt burden (41%-55% of income).")
        else:
            st.error(f"🔴 **High FOIR Risk ({foir_pct:.1f}%):** Excessive debt burden (> 55% of income).")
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
        foir_pct = ((est_emi + existing_emi) / income) * 100
        max_loan = calculate_max_loan(income, existing_emi, interest_rate, tenure_years)

        res_col1, res_col2 = st.columns([1, 1.2])
        with res_col1:
            if "Eligible" in status and "Not" not in status:
                st.success(f"### 🎉 Result: {status}")
            else:
                st.error(f"### ❌ Result: {status}")
            
            st.subheader("💡 Key Decision Factors")
            st.write(f"- **Credit Score ({credit_score}):** {'Strong (650+)' if credit_score >= 650 else 'Low (< 650 threshold)'}")
            st.write(f"- **FOIR Ratio:** {foir_pct:.1f}% of monthly income")
            st.write(f"- **Max Eligible Loan:** INR {max_loan:,.0f}")

        with res_col2:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob,
                title={'text': "Approval Probability (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#2ecc71" if prob >= 65 else ("#f39c12" if prob >= 45 else "#e74c3c")},
                    'steps': [
                        {'range': (0, 45), 'color': "rgba(231, 76, 60, 0.2)"},
                        {'range': (45, 65), 'color': "rgba(243, 156, 18, 0.2)"},
                        {'range': (65, 100), 'color': "rgba(46, 204, 113, 0.2)"}
                    ]
                     

                }
            ))
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

        if "Not Eligible" in status or prob < 65:
            st.subheader("🛠️ Actionable Tips to Improve Approval Chances")
            tips = []
            if credit_score < 700:
                tips.append(f"**Boost CIBIL Score:** Current score is {credit_score}. Paying credit card bills on time and reducing utilization to push it above **720+** can significantly increase approval odds.")
            if loan_amount > max_loan:
                tips.append(f"**Reduce Loan Amount or Add Co-Applicant:** Your requested loan (INR {loan_amount:,.0f}) exceeds your safe eligibility limit (INR {max_loan:,.0f}). Adding an earning **co-applicant** or lowering the loan amount helps.")
            if foir_pct > 50:
                tips.append(f"**Increase Loan Tenure:** Extending tenure beyond {tenure_years} years reduces monthly EMI and brings your FOIR ({foir_pct:.1f}%) below the 50% safe limit.")
            if not tips:
                tips.append("**Strengthen Profile:** Consider adding a salaried co-applicant or opting for a slightly longer tenure to lower monthly repayment stress.")
            for tip in tips:
                st.info(tip)

        ai_summary = ""
        with st.spinner("Generating Google AI Financial Advisor insights..."):
            try:
                prompt = f"""
                Applicant: {applicant_name}, Monthly Income: INR {income}, Loan Amount: INR {loan_amount}, 
                Credit Score: {credit_score}, Employment: {employment}, Education: {education},
                Estimated EMI: INR {est_emi:.0f}, FOIR Burden: {foir_pct:.1f}%, Max Eligible Loan: INR {max_loan:.0f}.
                ML Prediction: {status} (Probability: {prob}%).
                In 3 concise bullet points in plain English, explain the decision and give 1 personalized financial tip.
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
            "FOIR": f"{foir_pct:.1f}%"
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

if loan_amount > 0:
    st.subheader("📊 Tenure vs EMI Comparison & Amortization Schedule")
    tab1, tab2 = st.tabs(["📉 Tenure vs EMI Chart", "📅 Month-wise Amortization Schedule"])
    
    with tab1:
        tenures = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30]
        emi_list = [calculate_emi(loan_amount, interest_rate, t) for t in tenures]
        total_interest_list = [(calculate_emi(loan_amount, interest_rate, t) * t * 12) - loan_amount for t in tenures]
        tenure_df = pd.DataFrame({
            "Tenure (Years)": [f"{t} Yrs" for t in tenures],
            "Monthly EMI (INR)": emi_list,
            "Total Interest Payable (INR)": total_interest_list
        })
        fig_tenure = px.bar(tenure_df, x="Tenure (Years)", y="Monthly EMI (INR)", text_auto='.0f',
                            title=f"Monthly EMI Across Tenures for INR {loan_amount:,.0f} @ {interest_rate}%")
        st.plotly_chart(fig_tenure, use_container_width=True)

    with tab2:
        amort_df = generate_amortization(loan_amount, interest_rate, tenure_years)
        st.dataframe(amort_df, use_container_width=True, height=300)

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
