# 🏦 Smart Loan Approval & Affordability Advisor

An end-to-end **Machine Learning & Generative AI** web application built with **Streamlit** that evaluates loan eligibility, calculates repayment affordability (EMI, FOIR, LTV), explains model decisions visually, and provides personalized financial guidance powered by **Google Gemini AI**.

🔗 **Live App:** [Launch Smart Loan Approval Predictor](https://loanpredictionai-qeolhhk8hgagsff2g4g4hv.streamlit.app)

---

## ✨ Key Features

### 1. Credit Risk & Affordability Engine
* **Real-Time ML Prediction:** Uses a trained **Random Forest Classifier** to predict loan approval status and approval probability (%).
* **Approval Probability Gauge:** Interactive speedometer visualization showing approval likelihood (`0%–100%`).
* **FOIR Risk Color Coding:** Evaluates Fixed Obligation to Income Ratio with clear risk indicators (**Green** ≤ 40%, **Amber** 41%–55%, **Red** > 55%).
* **Max Eligible Loan Calculator:** Dynamically computes the maximum safe loan amount based on household income and existing EMIs.
* **LTV Ratio Check:** Validates Loan-to-Value against property/collateral value (80% threshold).

### 2. Explainable & Responsible AI
* **SHAP-Style Feature Impact Chart:** Visual breakdown showing how each factor (CIBIL score, household income, loan amount, employment, education) shifted approval odds.
* **Google Gemini AI Financial Advisor:** Generates tailored bullet-point explanations and actionable improvement tips in **English** and **தமிழ் (Tamil)**.
* **Actionable Rejection Tips:** Recommends concrete steps (CIBIL improvement, tenure adjustment, co-applicant addition) for borderline or rejected profiles.
* **Responsible AI Disclosure:** Evaluates creditworthiness strictly on financial parameters without demographic bias.

### 3. Interactive Simulators & Analytics
* **Tenure vs. EMI Comparison Chart:** Visualizes monthly EMI across tenures from 1 to 30 years.
* **Month-Wise Amortization Schedule:** Detailed principal, interest, and remaining balance breakdown.
* **What-If Simulator:** Real-time sliders to test how higher income or credit score changes loan eligibility.

### 4. Multi-Mode Tools & Reporting
* **Side-by-Side Applicant Comparison:** Compare two applicants across approval probability, EMI, and FOIR burden.
* **Batch CSV Prediction:** Upload bulk applicant records to generate and download batch approval predictions.
* **Model Comparison Lab:** Benchmarks **Logistic Regression**, **Random Forest**, and **XGBoost** across Accuracy, Precision, Recall, and F1-Score.
* **Exportable Reports:** Download official **PDF reports**, **CSV summaries**, and full session prediction history.

---

## 🛠️ Tech Stack
* **Frontend & Deployment:** Streamlit, Streamlit Community Cloud
* **Machine Learning:** Scikit-Learn (Random Forest, Logistic Regression), XGBoost, Pandas, NumPy
* **Generative AI:** Google Gemini API (`gemini-3.5-flash-lite`)
* **Visualization & Reporting:** Plotly, FPDF2

---

## 📂 Project Structure

```text
loan_prediction_Ai/
├── app.py               # Main Streamlit web application
├── train_model.py       # Offline model training & evaluation script
├── create_data.py       # Synthetic loan dataset generator
├── loan_data.csv        # Training dataset
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd loan_prediction_Ai
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set your Gemini API Key:**
   Create `.streamlit/secrets.toml` and add:
   ```toml
   GEMINI_API_KEY = "your_google_ai_studio_api_key"
   ```

4. **Launch the app:**
   ```bash
   streamlit run app.py
   ```
