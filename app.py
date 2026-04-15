import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import os

# ============================================
# PAGE SETUP
# ============================================
st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")

st.title("❤️ Heart Disease Risk Assessment")
st.write("Enter your medical information below to get a prediction")

# ============================================
# LOAD MODELS
# ============================================
@st.cache_resource
def load_models():
    """Load all the saved model files"""
    try:
        # Get the current directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Check what files exist (for debugging)
        if os.path.exists(current_dir):
            all_files = os.listdir(current_dir)
            pkl_files = [f for f in all_files if f.endswith('.pkl')]
            if pkl_files:
                st.sidebar.success(f"Found {len(pkl_files)} model files")
            else:
                st.sidebar.error("No .pkl files found!")
        
        # Load model
        model_path = os.path.join(current_dir, 'best_model_xgboost.pkl')
        if not os.path.exists(model_path):
            st.error(f"❌ Missing: best_model_xgboost.pkl")
            return None
        
        model = joblib.load(model_path)
        
        # Load preprocessing function
        preprocess_path = os.path.join(current_dir, 'preprocess_patient.pkl')
        if not os.path.exists(preprocess_path):
            st.error(f"❌ Missing: preprocess_patient.pkl")
            return None
        
        with open(preprocess_path, 'rb') as f:
            preprocess_fn = pickle.load(f)
        
        st.success("✅ Models loaded successfully!")
        return model, preprocess_fn
        
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

result = load_models()

if result is None:
    st.stop()
else:
    model, preprocess_fn = result

# ============================================
# INPUT FORM
# ============================================
st.subheader("📋 Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=120, value=50, step=1)
    sex = st.selectbox("Sex", ["Female", "Male"])
    chest_pain = st.selectbox("Chest Pain Type", [
        "Asymptomatic", 
        "Typical Angina", 
        "Atypical Angina", 
        "Non-anginal Pain"
    ])
    bp = st.number_input("Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120, step=5)
    cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=400, value=200, step=10)
    fbs = st.selectbox("Fasting Blood Sugar > 120", ["No", "Yes"])

with col2:
    ekg = st.selectbox("EKG Results", ["Normal", "ST-T Abnormality", "LVH"])
    max_hr = st.number_input("Maximum Heart Rate", min_value=60, max_value=220, value=150, step=5)
    exercise_angina = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
    st_depression = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0, step=0.5)
    slope = st.selectbox("Slope of ST Segment", ["Upsloping", "Flat", "Downsloping"])
    vessels = st.selectbox("Number of Major Vessels", [0, 1, 2, 3])
    thallium = st.selectbox("Thallium Stress Test", ["Normal", "Fixed Defect", "Reversible Defect"])

# ============================================
# MAP USER INPUTS TO NUMERIC VALUES
# ============================================
chest_pain_map = {
    "Asymptomatic": 1,
    "Typical Angina": 2,
    "Atypical Angina": 3,
    "Non-anginal Pain": 4
}

ekg_map = {
    "Normal": 1,
    "ST-T Abnormality": 2,
    "LVH": 3
}

slope_map = {
    "Upsloping": 1,
    "Flat": 2,
    "Downsloping": 3
}

thallium_map = {
    "Normal": 3,
    "Fixed Defect": 6,
    "Reversible Defect": 7
}

# ============================================
# PREDICT BUTTON
# ============================================
if st.button("🔍 Predict Heart Disease Risk", type="primary"):
    # Prepare patient data
    patient_data = {
        'Age': age,
        'Sex': 0 if sex == "Female" else 1,
        'Chest_pain_type': chest_pain_map[chest_pain],
        'BP': bp,
        'Cholesterol': cholesterol,
        'FBS_over_120': 0 if fbs == "No" else 1,
        'EKG_results': ekg_map[ekg],
        'Max_HR': max_hr,
        'Exercise_angina': 0 if exercise_angina == "No" else 1,
        'ST_depression': st_depression,
        'Slope_of_ST': slope_map[slope],
        'Number_of_vessels_fluro': vessels,
        'Thallium': thallium_map[thallium]
    }
    
    # Show entered data
    with st.expander("View entered data"):
        st.json(patient_data)
    
    # Make prediction
    try:
        with st.spinner("Analyzing patient data..."):
            processed = preprocess_fn(patient_data)
            probability = model.predict_proba(processed)[0][1]
            prediction = model.predict(processed)[0]
        
        # Display results
        st.subheader("📊 Results")
        
        risk_percent = probability * 100
        st.metric("Risk Probability", f"{risk_percent:.1f}%")
        st.progress(risk_percent / 100)
        
        if prediction == 1:
            st.error("⚠️ HIGH RISK - Heart Disease Detected")
            st.warning("Please consult a cardiologist for further evaluation.")
        else:
            st.success("✅ LOW RISK - No Heart Disease Detected")
            st.info("Maintain a healthy lifestyle with regular exercise and balanced diet.")
            
    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")

# ============================================
# SIDEBAR
# ============================================
with st.sidebar:
    st.header("ℹ️ About")
    st.write("This model uses XGBoost to predict heart disease risk.")
    st.write("Required files for deployment:")
    st.code("""
    - best_model_xgboost.pkl
    - scaler.pkl
    - feature_names.pkl
    - numerical_columns.pkl
    - categorical_columns.pkl
    - preprocess_patient.pkl
    """)
