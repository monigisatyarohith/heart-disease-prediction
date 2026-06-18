import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

# Set page config for a premium look
st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    # page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium dark mode / glassmorphism styling
st.markdown("""
<style>
    /* Main container styling */
    .reportview-container {
        background: #0e1117;
    }
    
    /* Header card */
    .header-card {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2.5rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .header-card h1 {
        margin: 0;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        font-size: 2.5rem;
    }
    .header-card p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    /* Glassmorphism cards for results */
    .result-card-healthy {
        background: rgba(46, 213, 115, 0.1);
        border: 1px solid rgba(46, 213, 115, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1rem;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.1);
    }
    .result-card-risk {
        background: rgba(255, 71, 87, 0.1);
        border: 1px solid rgba(255, 71, 87, 0.3);
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1rem;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.1);
    }
    
    /* Metric styling */
    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0.5rem 0;
    }
    
    /* Section headings */
    .section-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: #f1f2f6;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-left: 4px solid #3498db;
        padding-left: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load model and scaler
@st.cache_resource
def load_joblib_file(path):
    return joblib.load(path)

def load_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models/best_model.joblib")
    scaler_path = os.path.join(base_dir, "models/scaler.joblib")
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        return None, None
        
    model_payload = load_joblib_file(model_path)
    scaler = load_joblib_file(scaler_path)
    return model_payload, scaler

model_payload, scaler = load_artifacts()

# App layout
st.markdown("""
<div class="header-card">
    <h1>Cardiovascular Disease Risk Predictor</h1>
    <p>Predict risk of coronary heart disease using advanced machine learning on patient clinical vitals.</p>
</div>
""", unsafe_allow_html=True)

if model_payload is None or scaler is None:
    st.error("⚠️ Model artifacts not found! Please run the training and evaluation pipeline first to generate `models/best_model.joblib` and `models/scaler.joblib`.")
    st.info("You can run this in terminal: `python3 src/model_evaluation.py`")
else:
    # Sidebar for Patient Vitals
    st.sidebar.markdown("### 📋 Patient Demographics & Vitals")
    
    # Age
    age = st.sidebar.slider("Age (years)", min_value=1, max_value=100, value=52, step=1)
    
    # Sex
    sex_label = st.sidebar.radio("Sex", ["Female", "Male"], index=1)
    sex = 1.0 if sex_label == "Male" else 0.0
    
    # Chest Pain Type
    cp_dict = {
        "Typical Angina": 1.0,
        "Atypical Angina": 2.0,
        "Non-anginal Pain": 3.0,
        "Asymptomatic": 4.0
    }
    cp_label = st.sidebar.selectbox("Chest Pain Type", list(cp_dict.keys()), index=2)
    cp = cp_dict[cp_label]
    
    # Resting Blood Pressure
    trestbps = st.sidebar.slider("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=130, step=1)
    
    # Serum Cholesterol
    chol = st.sidebar.slider("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=240, step=1)
    
    # Fasting Blood Sugar
    fbs_label = st.sidebar.radio("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"], index=0)
    fbs = 1.0 if fbs_label == "Yes" else 0.0
    
    # Resting ECG
    restecg_dict = {
        "Normal": 0.0,
        "ST-T wave abnormality": 1.0,
        "Left ventricular hypertrophy": 2.0
    }
    restecg_label = st.sidebar.selectbox("Resting Electrocardiographic Results", list(restecg_dict.keys()), index=0)
    restecg = restecg_dict[restecg_label]
    
    # Max Heart Rate Achieved
    thalach = st.sidebar.slider("Maximum Heart Rate Achieved (bpm)", min_value=60, max_value=220, value=150, step=1)
    
    # Exercise Induced Angina
    exang_label = st.sidebar.radio("Exercise-Induced Angina", ["No", "Yes"], index=0)
    exang = 1.0 if exang_label == "Yes" else 0.0
    
    # ST Depression (oldpeak)
    oldpeak = st.sidebar.slider("ST depression induced by exercise relative to rest", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    
    # Slope
    slope_dict = {
        "Upsloping": 1.0,
        "Flat": 2.0,
        "Downsloping": 3.0
    }
    slope_label = st.sidebar.selectbox("Slope of the Peak Exercise ST Segment", list(slope_dict.keys()), index=1)
    slope = slope_dict[slope_label]
    
    # Major Vessels Colored
    ca = st.sidebar.slider("Number of Major Vessels (0-3) Colored by Fluoroscopy", min_value=0, max_value=3, value=0, step=1)
    
    # Thalassemia
    thal_dict = {
        "Normal": 3.0,
        "Fixed Defect": 6.0,
        "Reversable Defect": 7.0
    }
    thal_label = st.sidebar.selectbox("Thalassemia", list(thal_dict.keys()), index=0)
    thal = thal_dict[thal_label]
    
    # Construct input dataframe
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": float(ca),
        "thal": thal
    }])
    
    # Apply Standard Scaling to continuous columns only
    num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    input_data_scaled = input_data.copy()
    input_data_scaled[num_cols] = scaler.transform(input_data[num_cols])
    
    # Reorder columns to match model expected features
    features = model_payload["features"]
    input_data_scaled = input_data_scaled[features]
    
    # Run Prediction
    model = model_payload["model"]
    prediction = model.predict(input_data_scaled)[0]
    probabilities = model.predict_proba(input_data_scaled)[0]
    risk_percentage = probabilities[1] * 100
    
    # Main Dashboard Columns
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown('<div class="section-title">Risk Assessment Report</div>', unsafe_allow_html=True)
        
        # Style result card based on prediction
        if prediction == 1:
            st.markdown(f"""
            <div class="result-card-risk">
                <h3>⚠️ HIGH RISK DETECTED</h3>
                <p>The model predicts that this patient is at risk of coronary heart disease.</p>
                <div class="metric-value" style="color: #ff4757;">{risk_percentage:.1f}%</div>
                <p>Probability of heart disease presence.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card-healthy">
                <h3>✅ LOW RISK DETECTED</h3>
                <p>The model predicts that this patient has a low risk of coronary heart disease.</p>
                <div class="metric-value" style="color: #2ed573;">{risk_percentage:.1f}%</div>
                <p>Probability of heart disease presence.</p>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown('<div class="section-title">Patient Profile Summary</div>', unsafe_allow_html=True)
        summary_cols = st.columns(3)
        with summary_cols[0]:
            st.metric("Patient Age & Sex", f"{int(age)} y/o {sex_label}")
            st.metric("Resting BP", f"{int(trestbps)} mmHg")
        with summary_cols[1]:
            st.metric("Cholesterol", f"{int(chol)} mg/dl")
            st.metric("Max Heart Rate", f"{int(thalach)} bpm")
        with summary_cols[2]:
            st.metric("Chest Pain Type", cp_label)
            st.metric("Major Vessels (Fluoroscopy)", f"{int(ca)}")
            
    with col2:
        st.markdown('<div class="section-title">Model Diagnostics</div>', unsafe_allow_html=True)
        st.info(f"**Model in use:** {model_payload['model_name']} (Scikit-Learn)")
        st.success("**Model Accuracy:** 86.89% on unseen test set")
        
        # Display Feature Importance plots if available
        st.markdown("### Feature Importance Matrix")
        st.write("This diagram displays the coefficients of our Logistic Regression model. Positive values indicate features that increase the risk, while negative values indicate protective features (which lower the risk).")
        
        # Path to feature importance plot
        base_dir = os.path.dirname(os.path.abspath(__file__))
        imp_plot = os.path.join(base_dir, "notebooks/plots/feature_importance.png")
        if os.path.exists(imp_plot):
            st.image(imp_plot, width="stretch")
            
    # # Medical Disclaimer
    # st.markdown("---")
    # st.caption("🔴 **Disclaimer:** This web application is created for demonstration and educational purposes only. It is built using the Cleveland Clinic heart disease dataset and does not substitute professional medical advice, diagnosis, or treatment. Always consult a qualified medical professional for health concerns.")
