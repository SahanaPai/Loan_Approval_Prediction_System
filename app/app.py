from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# -------------------------------------------------
# Load Model Files
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, '..', 'model')

model = joblib.load(os.path.join(MODEL_DIR, 'loan_model.pkl'))
feature_columns = joblib.load(os.path.join(MODEL_DIR, 'feature_columns.pkl'))


# -------------------------------------------------
# Helper Functions
# -------------------------------------------------
def calculate_emi(loan_amount_thousands, annual_rate=8.5, months=360):
    """
    loan_amount_thousands: dataset loan amount (e.g., 120 means ₹120,000)
    annual_rate: annual interest rate in percent
    months: loan term in months
    """
    principal = loan_amount_thousands * 1000

    if principal <= 0 or months <= 0:
        return 0.0

    monthly_rate = annual_rate / (12 * 100)

    if monthly_rate == 0:
        return principal / months

    emi = (
        principal
        * monthly_rate
        * (1 + monthly_rate) ** months
        / ((1 + monthly_rate) ** months - 1)
    )

    return emi



def get_risk_level(probability):
    if probability >= 80:
        return 'Low Risk 🟢'
    elif probability >= 60:
        return 'Medium Risk 🟡'
    else:
        return 'High Risk 🔴'



def get_approval_tips(probability, credit_history, loan_amount, income):
    tips = []

    if probability < 80:
        if credit_history == 0:
            tips.append('Improve your credit history and pay dues on time.')

        if loan_amount > 200:
            tips.append('Consider reducing the requested loan amount.')

        if income < 4000:
            tips.append('Increasing income can improve approval chances.')

        tips.append('Adding a co-applicant with stable income may help.')
        tips.append('Maintain a low debt-to-income ratio.')

    if not tips:
        tips.append('Your profile looks strong. Maintain your credit score and income stability.')

    return tips


# -------------------------------------------------
# Routes
# -------------------------------------------------
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Read inputs
        Gender = int(request.form['Gender'])
        Married = int(request.form['Married'])
        Dependents = int(request.form['Dependents'])
        Education = int(request.form['Education'])
        Self_Employed = int(request.form['Self_Employed'])
        ApplicantIncome = float(request.form['ApplicantIncome'])
        CoapplicantIncome = float(request.form['CoapplicantIncome'])
        LoanAmount = float(request.form['LoanAmount'])
        Loan_Amount_Term = float(request.form['Loan_Amount_Term'])
        Credit_History = float(request.form['Credit_History'])
        Property_Area = int(request.form['Property_Area'])

        # Build input dataframe
        data = {
            'Gender': Gender,
            'Married': Married,
            'Dependents': Dependents,
            'Education': Education,
            'Self_Employed': Self_Employed,
            'ApplicantIncome': ApplicantIncome,
            'CoapplicantIncome': CoapplicantIncome,
            'LoanAmount': LoanAmount,
            'Loan_Amount_Term': Loan_Amount_Term,
            'Credit_History': Credit_History,
            'Property_Area': Property_Area
        }

        input_df = pd.DataFrame([data])
        input_df = input_df.reindex(columns=feature_columns, fill_value=0)

        # Prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0, 1] * 100

        # Result text
        if prediction == 1:
            prediction_text = '✅ Loan Approved'
            color = 'green'
        else:
            prediction_text = '❌ Loan Rejected'
            color = 'red'

        # Extra features
        risk_level = get_risk_level(probability)

        emi = calculate_emi(
            loan_amount_thousands=LoanAmount,
            annual_rate=8.5,
            months=int(Loan_Amount_Term)
        )

        total_income = ApplicantIncome + CoapplicantIncome
        monthly_income = total_income / 12 if total_income > 0 else 1
        dti = (emi / monthly_income) * 100

        tips = get_approval_tips(
            probability=probability,
            credit_history=Credit_History,
            loan_amount=LoanAmount,
            income=ApplicantIncome
        )

        return render_template(
            'index.html',
            prediction_text=prediction_text,
            probability=f'{probability:.2f}',
            risk_level=risk_level,
            emi=f'{emi:,.2f}',
            dti=f'{dti:.2f}',
            tips=tips,
            color=color
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f'Error: {e}',
            color='red'
        )


if __name__ == '__main__':
    app.run(debug=True)