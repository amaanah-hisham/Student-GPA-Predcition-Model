# app.py
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np

# LOAD MODELS & TRANSFORMERS
stress_model = joblib.load("stress_model.pkl")
stress_encoder = joblib.load("stress_encoder.pkl")

grade_model = joblib.load("gpa_classification_stacking.pkl")
grade_encoder = joblib.load("gpa_encoder.pkl")
grade_scaler = joblib.load("gpa_scaler.pkl")
grade_label_encoder = joblib.load("gpa_labelencoder.pkl")

# STREAMLIT UI
st.title("🎓 Student Stress & GPA Prediction App")

# Stress Level Assessment
st.header("Step 1: Stress Level Assessment")

# Stress Inputs
academic_stage = st.selectbox("Your Academic Stage", ["undergraduate", "high school", "post-graduate"])
peer_pressure = st.slider("Peer pressure (1-5)", 1, 5)
home_pressure = st.slider("Academic pressure from your home (1-5)", 1, 5)
study_env = st.selectbox("Study Environment", ["Peaceful", "disrupted", "Noisy"])
coping_strategy = st.selectbox(
    "Coping strategy",
    [
        "Analyze the situation and handle it with intellect",
        "Emotional breakdown (crying a lot)",
        "Social support (friends, family)"
    ]
)
bad_habits = st.selectbox("Bad habits like Smoking or Alcohol Consumption?", ["Yes", "No"])
academic_competition = st.slider("Academic competition (1-5)", 1, 5)

# Predict Stress 
stress_pred = None  
if st.button("Predict Stress Level"):
    stress_input = pd.DataFrame([{
        'Your Academic Stage': academic_stage,
        'Peer pressure': peer_pressure,
        'Academic pressure from your home': home_pressure,
        'Study Environment': study_env,
        'What coping strategy you use as a student?': coping_strategy,
        'Do you have any bad habits like smoking, drinking on a daily basis?': bad_habits,
        'What would you rate the academic  competition in your student life': academic_competition
    }])
    
    stress_encoded = stress_encoder.transform(stress_input)
    stress_pred_num = stress_model.predict(stress_encoded)[0]
    
    if stress_pred_num in [1, 2]:
        stress_pred = "Low"
    elif stress_pred_num == 3:
        stress_pred = "Moderate"
    else:
        stress_pred = "High"
    
    st.success(f"Predicted Stress Level: {stress_pred}")

if stress_pred is None:
    stress_pred = "Low"

# Academic Performance Inputs
st.header("Step 2: Academic Performance Inputs")

study_hours = st.number_input("Study Hours Per Day", min_value=0, max_value=24, value=5, step=1, format="%d")
extracurricular_hours = st.number_input("Extracurricular Hours Per Day", min_value=0, max_value=24, value=1, step=1, format="%d")
sleep_hours = st.number_input("Sleep Hours Per Day", min_value=0, max_value=24, value=7, step=1, format="%d")
social_hours = st.number_input("Social Hours Per Day", min_value=0, max_value=24, value=2, step=1, format="%d")
physical_activity = st.number_input("Physical Activity Hours Per Day", min_value=0, max_value=24, value=1, step=1, format="%d")

# Predict GPA 
if st.button("Predict GPA Category"):
    grade_input = pd.DataFrame([{
        'Study_Hours_Per_Day': study_hours,
        'Extracurricular_Hours_Per_Day': extracurricular_hours,
        'Sleep_Hours_Per_Day': sleep_hours,
        'Social_Hours_Per_Day': social_hours,
        'Physical_Activity_Hours_Per_Day': physical_activity,
        'Stress_Level': stress_pred
    }])

    # Feature Engineering
    grade_input['Study_x_Sleep'] = grade_input['Study_Hours_Per_Day'] * grade_input['Sleep_Hours_Per_Day']
    grade_input['Study_x_Activity'] = grade_input['Study_Hours_Per_Day'] * grade_input['Physical_Activity_Hours_Per_Day']
    grade_input['Sleep_x_Social'] = grade_input['Sleep_Hours_Per_Day'] * grade_input['Social_Hours_Per_Day']
    grade_input['Study_squared'] = grade_input['Study_Hours_Per_Day'] ** 2
    grade_input['Study_cubed'] = grade_input['Study_Hours_Per_Day'] ** 3
    grade_input['Extracurricular_Social_Sleep'] = (
        grade_input['Extracurricular_Hours_Per_Day'] + grade_input['Social_Hours_Per_Day'] + grade_input['Sleep_Hours_Per_Day']
    )

    # Encode, scale, predict
    grade_encoded = grade_encoder.transform(grade_input)
    grade_scaled = grade_scaler.transform(grade_encoded)
    predicted_class_num = grade_model.predict(grade_scaled)[0]
    predicted_class = grade_label_encoder.inverse_transform([predicted_class_num])[0]

    st.success(f"Predicted GPA Category: {predicted_class}")

    # SHAP Feature Contributions
    st.header("Feature Importance (SHAP)")

    # Background sample
    background = np.zeros((1, grade_scaled.shape[1]))
    explainer = shap.KernelExplainer(grade_model.predict, background)
    
    shap_values_list = explainer.shap_values(grade_scaled)
    shap_values = shap_values_list[0]

    all_feature_names = grade_encoder.get_feature_names_out()
    stress_indices = [i for i, f in enumerate(all_feature_names) if "Stress_Level" in f]
    selected_numeric_features = [
        "Study_Hours_Per_Day",
        "Extracurricular_Hours_Per_Day",
        "Sleep_Hours_Per_Day",
        "Social_Hours_Per_Day",
        "Physical_Activity_Hours_Per_Day"
    ]
    numeric_indices = [i for i, f in enumerate(all_feature_names) if any(f.endswith(nf) for nf in selected_numeric_features)]

    # Combine SHAP values
    if shap_values.ndim == 1:
        stress_shap = shap_values[stress_indices].sum()
        numeric_shap = shap_values[numeric_indices]
        shap_values_combined = np.concatenate(([stress_shap], numeric_shap)).reshape(1, -1)
    else:
        stress_shap = shap_values[:, stress_indices].sum(axis=1)
        numeric_shap = shap_values[:, numeric_indices]
        shap_values_combined = np.column_stack((stress_shap, numeric_shap))

    feature_names_combined = ["Stress"] + selected_numeric_features

    # Plot SHAP
    features_placeholder = np.zeros_like(shap_values_combined)

    # Create figure explicitly
    fig, ax = plt.subplots(figsize=(10,6))

    shap.summary_plot(
        shap_values_combined,
        features=features_placeholder,  # placeholder with same shape as shap_values_combined
        feature_names=feature_names_combined,
        plot_type='bar',
        show=False
    )

    # Pass the figure to Streamlit
    st.pyplot(fig)

