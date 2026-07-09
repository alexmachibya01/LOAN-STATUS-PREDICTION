import os
import streamlit as st
import pandas as pd
import joblib
from sklearn import svm
from sklearn.model_selection import train_test_split

MODEL_PATH = 'loan_model.joblib'


@st.cache_data
def load_and_preprocess_data(csv_path: str = 'dataset.csv'):
    df = pd.read_csv(csv_path)
    df = df.dropna()
    df.replace({'Loan_Status': {'N': 0, 'Y': 1}}, inplace=True)
    df = df.replace(to_replace='3+', value=4)
    df.replace(
        {
            'Married': {'No': 0, 'Yes': 1},
            'Gender': {'Male': 1, 'Female': 0},
            'Self_Employed': {'No': 0, 'Yes': 1},
            'Property_Area': {'Rural': 0, 'Semiurban': 1, 'Urban': 2},
            'Education': {'Graduate': 1, 'Not Graduate': 0},
        },
        inplace=True,
    )

    X = df.drop(columns=['Loan_ID', 'Loan_Status'])
    y = df['Loan_Status'].astype(int)
    return X, y


def train_model():
    X, y = load_and_preprocess_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.1,
        stratify=y,
        random_state=2,
    )
    model = svm.SVC(kernel='linear')
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    return model, X_train, X_test, y_train, y_test


def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def get_model():
    X, y = load_and_preprocess_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.1,
        stratify=y,
        random_state=2,
    )
    model = load_model()
    if model is None:
        model, X_train, X_test, y_train, y_test = train_model()
    return model, X_train, X_test, y_train, y_test


def get_user_input():
    st.sidebar.header('Applicant information')
    gender = st.sidebar.selectbox('Gender', ['Male', 'Female'])
    married = st.sidebar.selectbox('Married', ['No', 'Yes'])
    dependents = st.sidebar.selectbox('Dependents', ['0', '1', '2', '3+'])
    education = st.sidebar.selectbox('Education', ['Graduate', 'Not Graduate'])
    self_employed = st.sidebar.selectbox('Self Employed', ['No', 'Yes'])
    applicant_income = st.sidebar.number_input('Applicant Income', min_value=0, value=3000, step=500)
    coapplicant_income = st.sidebar.number_input('Coapplicant Income', min_value=0.0, value=0.0, step=500.0)
    loan_amount = st.sidebar.number_input('Loan Amount', min_value=0.0, value=100.0, step=10.0)
    loan_amount_term = st.sidebar.selectbox('Loan Amount Term (days)', [360.0, 120.0, 240.0, 180.0, 60.0, 300.0, 480.0, 36.0, 84.0, 12.0])
    credit_history = st.sidebar.selectbox('Credit History', [1.0, 0.0])
    property_area = st.sidebar.selectbox('Property Area', ['Rural', 'Semiurban', 'Urban'])

    values = {
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_amount_term,
        'Credit_History': credit_history,
        'Property_Area': property_area,
    }
    return pd.DataFrame([values])


def preprocess_user_input(df: pd.DataFrame) -> pd.DataFrame:
    df = df.replace(to_replace='3+', value=4)
    df.replace(
        {
            'Married': {'No': 0, 'Yes': 1},
            'Gender': {'Male': 1, 'Female': 0},
            'Self_Employed': {'No': 0, 'Yes': 1},
            'Property_Area': {'Rural': 0, 'Semiurban': 1, 'Urban': 2},
            'Education': {'Graduate': 1, 'Not Graduate': 0},
        },
        inplace=True,
    )
    return df


def main():
    st.set_page_config(page_title='Loan Status Predictor', layout='centered')
    st.title('Loan Status Prediction Web App')
    st.write('Enter applicant details in the sidebar and click Predict to see whether the loan is likely to be approved or rejected.')

    model, X_train, X_test, y_train, y_test = get_model()
    st.markdown('### Model performance')
    st.write(f'Training accuracy: {model.score(X_train, y_train):.3f}')
    st.write(f'Test accuracy: {model.score(X_test, y_test):.3f}')

    user_input = get_user_input()
    st.markdown('### Entered values')
    st.write(user_input)

    if st.button('Predict'):
        user_input_processed = preprocess_user_input(user_input)
        prediction = model.predict(user_input_processed)[0]
        status = 'Approved' if prediction == 1 else 'Rejected'
        st.markdown('### Prediction result')
        st.write(f'**Loan status:** {status}')


if __name__ == '__main__':
    main()
