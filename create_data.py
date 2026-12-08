import pandas as pd
import numpy as np


np.random.seed(42)
n = 500

data = {
    'ApplicantIncome': np.random.randint(20000, 150000, n),
    'LoanAmount': np.random.randint(50000, 1000000, n),
    'Credit_Score': np.random.randint(300, 850, n),
    'Employment_Status': np.random.choice(['Salaried', 'Self-Employed'], n),
    'Education': np.random.choice(['Graduate', 'Not Graduate'], n)
}

df = pd.DataFrame(data)


df['Loan_Status'] = np.where(
    (df['Credit_Score'] >= 650) & (df['ApplicantIncome'] * 12 >= df['LoanAmount'] * 0.4),
    'Approved',
    'Rejected'
)


df.to_csv('loan_data.csv', index=False)
print("Success! loan_data.csv file created.")