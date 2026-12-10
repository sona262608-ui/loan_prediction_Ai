import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime
import requests
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Smart Loan Approval Predictor", page_icon="🏦", layout="wide")

# 1. Google AI Studio Setup
try:
    API_KEY = st.secrets["GEMINI_API_KEY"].strip()
except Exception:
    API_KEY = "YOUR_LOCAL_API_KEY"

def ask_gemini_advisor(prompt_text):
    host = ".".join(["generativelanguage", "googleapis", "com"])
        url = f"https://{host}/v1beta/models/gemini-3.5-flash-lite:generateContent?key={API_KEY}"
    payload = {"contents": [{"parts": [{"text": prompt_text}]}]}
    res = requests.post(url, json=payload, timeout=20)
    if res.status_code == 200:
        data = res.json()
        first_cand = next(iter(data.get("candidates", [])))
        first_part = next(iter(first_cand["content"]["parts"]))
        return first_part["text"]
    else:
        raise Exception(f"HTTP {res.status_code}: {res.text}")


# 2. Train & Compare ML Models (LR vs RF vs XGBoost)
@st.cache_resource
def load_and_train_models():
    df = pd.read_csv('loan_data.csv')
    df['Employment_Status'] = df['Employment_Status'].map({'Salaried': 1, 'Self-Employed': 0})
    df['Education'] = df['Education'].map({'Graduate': 1, 'Not Graduate': 0})
    df['Loan_Status'] = df['Loan_Status'].map({'Approved': 1, 'Rejected': 0})

    feature_cols = ['ApplicantIncome', 'LoanAmount', 'Credit_Score', 'Employment_Status', 'Education']
    X = df[feature_cols]
    y = df['Loan_Status']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, eval_metric='logloss')
    }

    metrics_list = []
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        metrics_list.append({
            "Model": name,
            "Accuracy (%)": round(accuracy_score(y_test, preds) * 100, 2),
            "Precision (%)": round(precision_score(y_test, preds, zero_division=0) * 100, 2),
            "Recall (%)": round(recall_score(y_test, preds, zero_division=0) * 100, 2),
            "F1-Score (%)": round(f1_score(y_test, preds, zero_division=0) * 100, 2)
        })

    # Retrain primary RF model on full data for best production prediction
    primary_model = RandomForestClassifier(n_estimators=100, random_state=42)
    primary_model.fit(X, y)

    # Baseline averages for SHAP-style local feature contribution
    baselines = {
        "ApplicantIncome": float(X['ApplicantIncome'].median()),
        "LoanAmount": float(X['LoanAmount'].median()),
        "Credit_Score": float(X['Credit_Score'].median()),
        "Employment_Status": 1,
        "Education": 1
    }
    return primary_model, pd.DataFrame(metrics_list), baselines

model, model_metrics_df, baselines = load_and_train_models()

if 'history' not in st.session_state:
    st.session_state.history = []

# Sidebar: Language Toggle & Demo Profiles
lang = st.sidebar.radio("🌐 Language / மொழி", ["English", "தமிழ் (Tamil)"])
is_ta = (lang == "தமிழ் (Tamil)")

SAMPLE_PROFILES = {
    "Custom Input": {"name": "", "age": 32, "dep": 1, "income": 60000, "co_income": 0, "loan": 300000, "prop_val": 500000, "purpose": "Home", "score": 740, "emp": "Salaried", "edu": "Graduate", "rate": 9.5, "tenure": 3, "existing_emi": 5000},
    "Strong Applicant (High Approval)": {"name": "Arjun Kumar", "age": 35, "dep": 2, "income": 110000, "co_income": 40000, "loan": 400000, "prop_val": 800000, "purpose": "Home", "score": 810, "emp": "Salaried", "edu": "Graduate", "rate": 8.5, "tenure": 5, "existing_emi": 0},
    "Borderline Applicant (Moderate Risk)": {"name": "Priya Nair", "age": 29, "dep": 1, "income": 45000, "co_income": 15000, "loan": 500000, "prop_val": 600000, "purpose": "Business", "score": 665, "emp": "Self-Employed", "edu": "Graduate", "rate": 11.0, "tenure": 4, "existing_emi": 8000},
    "High Risk Applicant (Likely Rejected)": {"name": "Karthik R", "age": 24, "dep": 3, "income": 25000, "co_income": 0, "loan": 800000, "prop_val": 850000, "purpose": "Personal", "score": 520, "emp": "Self-Employed", "edu": "Not Graduate", "rate": 13.5, "tenure": 5, "existing_emi": 10000}
}

def calculate_emi(principal, annual_rate, years):
    r = (annual_rate / 12) / 100
    n = years * 12
    if r == 0:
        return principal / n
    return principal * r * ((1 + r) ** n) / (((1 + r) ** n) - 1)

def calculate_max_loan(total_monthly_income, existing_emi, annual_rate, years, max_foir=0.50):
    max_allowed_emi = (total_monthly_income * max_foir) - existing_emi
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

def predict_loan(total_income, loan_amount, credit_score, employment, education):
    emp_val = 1 if employment == "Salaried" else 0
    edu_val = 1 if education == "Graduate" else 0
    features = pd.DataFrame([[total_income, loan_amount, credit_score, emp_val, edu_val]], 
                            columns=['ApplicantIncome', 'LoanAmount', 'Credit_Score', 'Employment_Status', 'Education'])
    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1] * 100
    status = "Eligible (Approved)" if pred == 1 else "Not Eligible (Rejected)"
    return status, round(prob, 1)

def compute_feature_contributions(total_income, loan_amount, credit_score, employment, education):
    emp_val = 1 if employment == "Salaried" else 0
    edu_val = 1 if education == "Graduate" else 0
    current = {
        "ApplicantIncome": total_income,
        "LoanAmount": loan_amount,
        "Credit_Score": credit_score,
        "Employment_Status": emp_val,
        "Education": edu_val
    }
    labels = {
        "Credit_Score": "CIBIL Credit Score",
        "ApplicantIncome": "Household Monthly Income",
        "LoanAmount": "Requested Loan Amount",
        "Employment_Status": "Employment Type",
        "Education": "Education Level"
    }
    _, current_prob = predict_loan(total_income, loan_amount, credit_score, employment, education)
    impacts = []
    for col, label in labels.items():
        temp = current.copy()
        temp[col] = baselines[col]
        df_temp = pd.DataFrame([[temp['ApplicantIncome'], temp['LoanAmount'], temp['Credit_Score'], temp['Employment_Status'], temp['Education']]],
                               columns=['ApplicantIncome', 'LoanAmount', 'Credit_Score', 'Employment_Status', 'Education'])
        base_prob = model.predict_proba(df_temp)[0][1] * 100
        diff = round(current_prob - base_prob, 1)
        impacts.append({"Feature": label, "Impact on Approval (%)": diff})
    return pd.DataFrame(impacts).sort_values(by="Impact on Approval (%)")

# Sidebar Navigation & History
st.sidebar.divider()
st.sidebar.header("⚡ Quick Demo Profiles" if not is_ta else "⚡ மாதிரி விண்ணப்பதாரர்கள்")
selected_profile = st.sidebar.selectbox("Load a Sample Applicant:", list(SAMPLE_PROFILES.keys()))
defaults = SAMPLE_PROFILES[selected_profile]

st.sidebar.divider()
st.sidebar.header("📜 Session Prediction History" if not is_ta else "📜 முந்தைய கணிப்புகள்")
if st.sidebar.button("Clear History"):
    st.session_state.history = []

if st.session_state.history:
    hist_df = pd.DataFrame(st.session_state.history)
    st.sidebar.dataframe(hist_df[["Time", "Name", "Status", "Probability"]], hide_index=True)
else:
    st.sidebar.info("No predictions checked in this session yet.")

# Main Header & Navigation Tabs
if is_ta:
    st.title("🏦 ஸ்மார்ட் கடன் தகுதி மற்றும் AI ஆலோசனை செயலி")
else:
    st.title("🏦 Smart Loan Approval & Affordability Advisor")

main_tab1, main_tab2 = st.tabs([
    "🏦 Loan Eligibility Predictor" if not is_ta else "🏦 கடன் தகுதி கணிப்பான்",
    "📊 Model Comparison Lab (LR vs RF vs XGBoost)" if not is_ta else "📊 மாதிரி ஒப்பீடு (LR vs RF vs XGBoost)"
])
with main_tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1️⃣ Applicant & Family Details" if not is_ta else "1️⃣ விண்ணப்பதாரர் விவரங்கள்")
        applicant_name = st.text_input("Applicant Full Name *" if not is_ta else "விண்ணப்பதாரர் பெயர் *", value=defaults["name"], placeholder="Enter applicant name")
        
        c1_a, c1_b = st.columns(2)
        age = c1_a.number_input("Age (Years) *" if not is_ta else "வயது *", min_value=18, max_value=80, value=defaults["age"])
        dependents = c1_b.number_input("Dependents" if not is_ta else "சார்ந்திருப்பவர்கள்", min_value=0, max_value=10, value=defaults["dep"])
        
        income = st.number_input("Applicant Monthly Income (INR) *" if not is_ta else "மாத வருமானம் (INR) *", min_value=0, value=defaults["income"], step=5000)
        co_income = st.number_input("Co-Applicant Monthly Income (INR)" if not is_ta else "இணை விண்ணப்பதாரர் வருமானம் (INR)", min_value=0, value=defaults["co_income"], step=5000)
        
        credit_score = st.slider("CIBIL / Credit Score *" if not is_ta else "சிபில் (CIBIL) மதிப்பெண் *", 300, 850, defaults["score"])
        employment = st.selectbox("Employment Status *" if not is_ta else "வேலைவாய்ப்பு நிலை *", ["Select...", "Salaried", "Self-Employed"], index=1 if defaults["emp"]=="Salaried" else 2)
        education = st.selectbox("Education Level *" if not is_ta else "கல்வித் தகுதி *", ["Select...", "Graduate", "Not Graduate"], index=1 if defaults["edu"]=="Graduate" else 2)

    with col2:
        st.subheader("2️⃣ Loan, Property & FOIR Risk" if not is_ta else "2️⃣ கடன் மற்றும் சொத்து விவரங்கள்")
        purpose_options = ["Home", "Education", "Business", "Personal", "Vehicle"]
        loan_purpose = st.selectbox("Loan Purpose *" if not is_ta else "கடன் நோக்கம் *", purpose_options, index=purpose_options.index(defaults["purpose"]))
        loan_amount = st.number_input("Requested Loan Amount (INR) *" if not is_ta else "கோரும் கடன் தொகை (INR) *", min_value=0, value=defaults["loan"], step=25000)
        property_value = st.number_input("Property / Collateral Value (INR)" if not is_ta else "சொத்து மதிப்பு (INR)", min_value=0, value=defaults["prop_val"], step=50000)
        
        interest_rate = st.number_input("Annual Interest Rate (%)" if not is_ta else "ஆண்டு வட்டி விகிதம் (%)", min_value=1.0, max_value=30.0, value=float(defaults["rate"]), step=0.5)
        tenure_years = st.slider("Loan Tenure (Years)" if not is_ta else "கடன் காலம் (ஆண்டுகள்)", 1, 30, defaults["tenure"])
        existing_emi = st.number_input("Existing Monthly EMIs (INR)" if not is_ta else "தற்போதைய மாத EMI (INR)", min_value=0, value=defaults["existing_emi"], step=1000)

        total_household_income = income + co_income
        if loan_amount > 0 and total_household_income > 0:
            est_emi = calculate_emi(loan_amount, interest_rate, tenure_years)
            total_emi = est_emi + existing_emi
            foir_pct = (total_emi / total_household_income) * 100
            max_loan = calculate_max_loan(total_household_income, existing_emi, interest_rate, tenure_years)

            m1, m2 = st.columns(2)
            m1.metric("Estimated New EMI", f"INR {est_emi:,.0f}")
            m2.metric("Max Eligible Loan (50% FOIR)", f"INR {max_loan:,.0f}")

            if foir_pct <= 40:
                st.success(f"🟢 **Low FOIR Risk ({foir_pct:.1f}%):** Healthy repayment capacity (<= 40% of household income).")
            elif foir_pct <= 55:
                st.warning(f"🟡 **Moderate FOIR Risk ({foir_pct:.1f}%):** Borderline debt burden (41%-55% of household income).")
            else:
                st.error(f"🔴 **High FOIR Risk ({foir_pct:.1f}%):** Excessive debt burden (> 55% of household income).")

            if property_value > 0:
                ltv_pct = (loan_amount / property_value) * 100
                if ltv_pct > 80:
                    st.warning(f"⚠️ **High LTV Ratio ({ltv_pct:.1f}%):** Banks typically cap Loan-to-Value at 80%.")
                else:
                    st.info(f"🏠 **Healthy LTV Ratio ({ltv_pct:.1f}%):** Well within the 80% collateral threshold.")

    st.divider()

    btn_label = "🔍 Evaluate Loan Eligibility" if not is_ta else "🔍 கடன் தகுதியை சரிபார்க்கவும்"
    if st.button(btn_label, type="primary"):
        errors = []
        if not applicant_name.strip():
            errors.append("Applicant Full Name is required.")
        if age < 21 or age > 65:
            errors.append("Applicant age must be between 21 and 65 years for standard loan eligibility.")
        if (age + tenure_years) > 70:
            errors.append(f"Age at loan maturity ({age + tenure_years} yrs) exceeds the 70-year bank limit. Reduce tenure.")
        if income <= 0:
            errors.append("Applicant Monthly Income must be greater than INR 0.")
        if loan_amount <= 0:
            errors.append("Requested Loan Amount must be greater than INR 0.")
        if employment == "Select...":
            errors.append("Please select an Employment Status.")
        if education == "Select...":
            errors.append("Please select an Education Level.")

        if errors:
            for err in errors:
                st.error(f"🚨 {err}")
        else:
            total_household_income = income + co_income
            status, prob = predict_loan(total_household_income, loan_amount, credit_score, employment, education)
            est_emi = calculate_emi(loan_amount, interest_rate, tenure_years)
            foir_pct = ((est_emi + existing_emi) / total_household_income) * 100
            max_loan = calculate_max_loan(total_household_income, existing_emi, interest_rate, tenure_years)

            res_col1, res_col2 = st.columns([1, 1.2])
            with res_col1:
                if "Eligible" in status and "Not" not in status:
                    st.success(f"### 🎉 Result: {status}")
                else:
                    st.error(f"### ❌ Result: {status}")
                
                st.subheader("💡 Key Decision Factors" if not is_ta else "💡 முக்கிய காரணிகள்")
                st.write(f"- **Credit Score ({credit_score}):** {'Strong (650+)' if credit_score >= 650 else 'Low (< 650 threshold)'}")
                st.write(f"- **Combined Household Income:** INR {total_household_income:,.0f}/month")
                st.write(f"- **FOIR Ratio:** {foir_pct:.1f}% of household income")
                st.write(f"- **Loan Purpose & Age:** {loan_purpose} Loan | Age {age} ({dependents} dependents)")

            with res_col2:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob,
                    number={'suffix': "%"},
                    title={'text': "Approval Probability"},
                    gauge={
                        'axis': {'range': (0, 100), 'tickwidth': 1},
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

            # SHAP-Style Local Feature Impact Chart ("Why Approved / Rejected?")
            st.subheader("🧠 SHAP Explainability: Why Approved / Rejected?" if not is_ta else "🧠 முடிவுக்கான காரண விளக்கம் (Feature Impact)")
            impact_df = compute_feature_contributions(total_household_income, loan_amount, credit_score, employment, education)
            impact_df["Direction"] = impact_df["Impact on Approval (%)"].apply(lambda x: "Positive (+)" if x >= 0 else "Negative (-)")
            fig_shap = px.bar(
                impact_df,
                x="Impact on Approval (%)",
                y="Feature",
                orientation='h',
                color="Direction",
                color_discrete_map={"Positive (+)": "#2ecc71", "Negative (-)": "#e74c3c"},
                text_auto=True,
                title="How Each Factor Shifted Approval Probability vs. Average Applicant"
            )
            fig_shap.update_layout(height=300)
            st.plotly_chart(fig_shap, use_container_width=True)

            if "Not Eligible" in status or prob < 65:
                st.subheader("🛠️ Actionable Tips to Improve Approval Chances" if not is_ta else "🛠️ கடன் அனுமதி பெற ஆலோசனைகள்")
                tips = []
                if credit_score < 700:
                    tips.append(f"**Boost CIBIL Score:** Current score is {credit_score}. Paying credit card bills on time and reducing utilization above **720+** improves approval odds.")
                if loan_amount > max_loan:
                    tips.append(f"**Reduce Loan or Add Co-Applicant:** Requested loan (INR {loan_amount:,.0f}) exceeds safe eligibility (INR {max_loan:,.0f}). Adding an earning co-applicant helps.")
                if foir_pct > 50:
                    tips.append(f"**Increase Loan Tenure:** Extending tenure beyond {tenure_years} years lowers monthly EMI and brings FOIR ({foir_pct:.1f}%) under 50%.")
                if not tips:
                    tips.append("**Strengthen Profile:** Consider adding collateral or opting for a longer tenure to reduce monthly repayment burden.")
                for tip in tips:
                    st.info(tip)

            ai_summary = ""
            with st.spinner("Generating Google AI Financial Advisor insights..."):
                try:
                    lang_instruction = "Respond in simple Tamil (தமிழ்) using clear financial terms." if is_ta else "Respond in plain English."
                    prompt = f"""
                    Applicant: {applicant_name}, Age: {age}, Dependents: {dependents}, Purpose: {loan_purpose},
                    Applicant Income: INR {income}, Co-Applicant Income: INR {co_income}, Loan Amount: INR {loan_amount}, 
                    Credit Score: {credit_score}, Employment: {employment}, Education: {education},
                    Estimated EMI: INR {est_emi:.0f}, FOIR Burden: {foir_pct:.1f}%, Max Eligible Loan: INR {max_loan:.0f}.
                    ML Prediction: {status} (Probability: {prob}%).
                    {lang_instruction}
                    In 3 concise bullet points, explain the decision and give 1 personalized financial improvement tip.
                    """
                    ai_summary = ask_gemini_advisor(prompt)
                    st.subheader("🤖 Google AI Financial Advisor" if not is_ta else "🤖 AI நிதி ஆலோசகர்")
                    st.write(ai_summary)
                except Exception as e:
                    st.warning(f"AI Advisor unavailable right now: {e}")

            record = {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Name": applicant_name,
                "Purpose": loan_purpose,
                "Total Income": total_household_income,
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
            tenures = (1, 2, 3, 5, 7, 10, 15, 20, 25, 30)
            emi_list = [calculate_emi(loan_amount, interest_rate, t) for t in tenures]
            tenure_df = pd.DataFrame({
                "Tenure (Years)": [f"{t} Yrs" for t in tenures],
                "Monthly EMI (INR)": emi_list
            })
            fig_tenure = px.bar(tenure_df, x="Tenure (Years)", y="Monthly EMI (INR)", text_auto='.0f',
                                title=f"Monthly EMI Across Tenures for INR {loan_amount:,.0f} @ {interest_rate}%")
            st.plotly_chart(fig_tenure, use_container_width=True)

        with tab2:
            amort_df = generate_amortization(loan_amount, interest_rate, tenure_years)
            st.dataframe(amort_df, use_container_width=True, height=300)

    st.divider()

    st.subheader("🎛️ Interactive What-If Analysis Simulator")
    wf_col1, wf_col2, wf_col3 = st.columns(3)
    with wf_col1:
        wf_income = st.number_input("What-If Total Monthly Income (INR)", min_value=5000, value=max(5000, income + co_income), step=5000, key="wf_inc")
    with wf_col2:
        wf_score = st.slider("What-If CIBIL / Credit Score", 300, 850, credit_score, key="wf_score")
    with wf_col3:
        wf_emp = employment if employment != "Select..." else "Salaried"
        wf_edu = education if education != "Select..." else "Graduate"
        wf_loan = loan_amount if loan_amount > 0 else 300000
        wf_status, wf_prob = predict_loan(wf_income, wf_loan, wf_score, wf_emp, wf_edu)
        st.metric("Simulated Outcome", wf_status, f"{wf_prob}% Approval Probability")

with main_tab2:
    st.subheader("🔬 Machine Learning Model Benchmark (LR vs Random Forest vs XGBoost)")
    st.write("Comparison of three classification algorithms trained on `loan_data.csv` (80/20 train-test split):")
    
    st.dataframe(model_metrics_df, use_container_width=True, hide_index=True)

    melted_df = model_metrics_df.melt(id_vars="Model", var_name="Metric", value_name="Score (%)")
    fig_models = px.bar(melted_df, x="Model", y="Score (%)", color="Metric", barmode="group", text_auto='.1f',
                        title="Model Performance Comparison Across Key Metrics")
    st.plotly_chart(fig_models, use_container_width=True)

    best_model = model_metrics_df.sort_values(by="F1-Score (%)", ascending=False)["Model"].values.item(0)

    st.success(f"🏆 **Top Performing Model:** **{best_model}** achieves the highest balanced F1-Score on this dataset.")

st.divider()
st.caption("⚖️ **Fairness & Responsible AI Note:** This tool evaluates creditworthiness strictly on financial parameters (income, repayment capacity, credit score, and employment). It does not collect or discriminate based on gender, caste, religion, or region. Predictions are advisory estimates and subject to official bank verification.")
