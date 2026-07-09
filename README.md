# Loan Status Prediction Streamlit App

This project contains a simple Streamlit interface for testing the loan approval model from `Loan _Status_Prediction.ipynb`.

## Setup

```bash
cd '/home/machibya/Desktop/PROJECTS/LOAN STATUS PREDICTION'
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

## Notes

- On first run, the app trains the model and saves it to `loan_model.joblib`.
- Subsequent runs reuse the saved model file for faster startup.

- The app reads `dataset.csv` and trains the model at startup.
- Use the sidebar to enter applicant details and click `Predict`.
