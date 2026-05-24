import streamlit as st
import joblib
import numpy as np

# Load the saved model
model = joblib.load('models/heart_model.pkl')

st.title("Heart Disease Prediction System")
st.write("Enter the following details to check your heart health status:")

# Create input fields for the user
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=25)
    sex = st.selectbox("Sex (1 = Male, 0 = Female)", [1, 0])
    cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=120)
    chol = st.number_input("Serum Cholestoral in mg/dl", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = true; 0 = false)", [0, 1])

with col2:
    restecg = st.selectbox("Resting Electrocardiographic results (0-2)", [0, 1, 2])
    thalach = st.number_input("Maximum Heart Rate Achieved", min_value=50, max_value=250, value=150)
    exang = st.selectbox("Exercise Induced Angina (1 = yes; 0 = no)", [0, 1])
    oldpeak = st.number_input("ST depression induced by exercise", min_value=0.0, max_value=10.0, value=1.0)
    slope = st.selectbox("Slope of the peak exercise ST segment (0-2)", [0, 1, 2])
    ca = st.selectbox("Number of major vessels (0-3)", [0, 1, 2, 3])
    thal = st.selectbox("Thal (0 = normal; 1 = fixed defect; 2 = reversable defect)", [0, 1, 2])

# Prediction button
if st.button("Predict"):
    features = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
    prediction = model.predict(features)
    
    if prediction[0] == 1:
        st.error("Warning! The system predicts a high risk of Heart Disease.")
    else:
        st.success("Good news! The system predicts a low risk of Heart Disease.")