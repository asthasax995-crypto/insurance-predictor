import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/rf_model.pkl")

st.title("🏥 Medical Insurance Cost Predictor")

st.write("Enter your details below:")

# User inputs
age = st.number_input("Age", min_value=18, max_value=100, value=30)
sex = st.selectbox("Gender", ["male", "female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=25.0)
children = st.number_input("Number of Children", min_value=0, max_value=5, value=0)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox(
    "Region",
    ["southwest", "southeast", "northwest", "northeast"]
)

# Convert text to numbers (same as training)
sex = 0 if sex == "male" else 1
smoker = 1 if smoker == "yes" else 0
region = {
    "southwest": 0,
    "southeast": 1,
    "northwest": 2,
    "northeast": 3
}[region]

# Prediction button
if st.button("Predict Insurance Cost"):
    input_data = pd.DataFrame(
        [[age, sex, bmi, children, smoker, region]],
        columns=["age", "sex", "bmi", "children", "smoker", "region"]
    )

    prediction = model.predict(input_data)

    st.success(f"💰 Estimated Insurance Cost: ₹ {prediction[0]:,.2f}")