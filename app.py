import streamlit as st
import pandas as pd
import joblib

model = joblib.load("stroke_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

st.set_page_config(
    page_title="Stroke Risk Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Stroke Risk Prediction System")

st.write(
    "Enter the patient's information to estimate their predicted stroke risk."
)

st.header("Patient Information")

gender = st.selectbox(
    "Gender",
    ["Male", "Female", "Other"]
)

age = st.number_input(
    "Age",
    min_value=0,
    max_value=120,
    value=50
)

hypertension = st.selectbox(
    "Hypertension",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

heart_disease = st.selectbox(
    "Heart Disease",
    [0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

ever_married = st.selectbox(
    "Ever Married",
    ["Yes", "No"]
)

work_type = st.selectbox(
    "Work Type",
    [
        "Private",
        "Self-employed",
        "Govt_job",
        "children",
        "Never_worked"
    ]
)

residence_type = st.selectbox(
    "Residence Type",
    ["Urban", "Rural"]
)

avg_glucose_level = st.number_input(
    "Average Glucose Level",
    min_value=0.0,
    max_value=500.0,
    value=100.0
)

bmi = st.number_input(
    "BMI",
    min_value=10.0,
    max_value=70.0,
    value=25.0
)

smoking_status = st.selectbox(
    "Smoking Status",
    [
        "formerly smoked",
        "never smoked",
        "smokes",
        "Unknown"
    ]
)

if st.button("🔍 Predict Stroke Risk"):

    patient = pd.DataFrame({
        "gender": [gender],
        "age": [age],
        "hypertension": [hypertension],
        "heart_disease": [heart_disease],
        "ever_married": [ever_married],
        "work_type": [work_type],
        "Residence_type": [residence_type],
        "avg_glucose_level": [avg_glucose_level],
        "bmi": [bmi],
        "smoking_status": [smoking_status]
    })

    patient_processed = preprocessor.transform(patient)

    probability = model.predict_proba(
        patient_processed
    )[0][1]

    threshold = 0.20

    st.divider()

    st.header("📊 Risk Assessment")

    st.metric(
        "Predicted Stroke Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(min(probability, 1.0))

    if probability >= threshold:
        st.error("⚠️ HIGHER PREDICTED STROKE RISK")
    else:
        st.success("✅ LOWER PREDICTED STROKE RISK")

    st.divider()

    st.header("🔎 Patient Risk Factors")

    factors = []

    if age >= 60:
        factors.append("Age is 60 or above.")

    if hypertension == 1:
        factors.append("Hypertension is present.")

    if heart_disease == 1:
        factors.append("Heart disease is present.")

    if avg_glucose_level >= 140:
        factors.append("Average glucose level is elevated.")

    if bmi >= 30:
        factors.append("BMI is in the obese range.")

    if smoking_status == "smokes":
        factors.append("Current smoking status was reported.")

    if smoking_status == "formerly smoked":
        factors.append("Previous smoking history was reported.")

    if factors:
        for factor in factors:
            st.write("• " + factor)
    else:
        st.write(
            "No specific risk factors were identified from the entered information."
        )

    st.divider()

    st.header("💡 General Recommendations")

    recommendations = []

    if hypertension == 1:
        recommendations.append(
            "🩸 Monitor blood pressure regularly and discuss appropriate "
            "management with a qualified healthcare professional."
        )

    if heart_disease == 1:
        recommendations.append(
            "❤️ Continue appropriate cardiovascular care and discuss "
            "stroke-risk management with a qualified healthcare professional."
        )

    if avg_glucose_level >= 140:
        recommendations.append(
            "🩸 Consider discussing blood glucose management and healthy "
            "lifestyle choices with a healthcare professional."
        )

    if bmi >= 30:
        recommendations.append(
            "🥗 Maintaining a healthy weight through balanced nutrition "
            "and appropriate physical activity may support cardiovascular health."
        )

    if smoking_status == "smokes":
        recommendations.append(
            "🚭 Consider getting support to quit smoking."
        )

    if smoking_status == "formerly smoked":
        recommendations.append(
            "🚭 Continuing to avoid smoking can support long-term health."
        )

    recommendations.append(
        "🏃 Maintain regular physical activity appropriate for your abilities."
    )

    recommendations.append(
        "🥗 Maintain a balanced and nutritious diet."
    )

    recommendations.append(
        "🩺 Consider regular health check-ups to monitor cardiovascular risk factors."
    )

    for recommendation in recommendations:
        st.write("• " + recommendation)

    st.divider()

    st.caption(
        "This system provides a machine-learning-based risk estimate "
        "for educational and research purposes. It is not a medical "
        "diagnosis or a substitute for professional medical advice."
    )
   