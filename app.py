import os
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="AI Clinical Decision Support System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling matching the CDSS Dashboard UI
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {
        background-color: #0b2545;
        color: white;
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    .metric-card {
        background-color: #f0f6ff;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        border: 1px solid #d6e4ff;
    }
    .risk-high {
        background-color: #ffe5e5;
        border-left: 6px solid #d90429;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 15px;
    }
    .risk-low {
        background-color: #e6f7ed;
        border-left: 6px solid #2b9348;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 15px;
    }
    .insight-box {
        background-color: #eef4fc;
        padding: 16px;
        border-radius: 10px;
        border: 1px solid #cfe0f5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Load model & data (auto-train if missing)
MODEL_PATH = "models/cdss_model.pkl"
DATA_PATH = "data/heart_disease_sample.csv"
METRICS_PATH = "models/metrics.json"

if not os.path.exists(MODEL_PATH) or not os.path.exists(DATA_PATH):
    import train_model
    os.system("python train_model.py")

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)
with open(METRICS_PATH, "r") as f:
    metrics = json.load(f)

if "history" not in st.session_state:
    st.session_state.history = []

# Sidebar Navigation
with st.sidebar:
    st.markdown("## 💓 AI Clinical Decision Support System")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["Home", "Dashboard", "Patient History", "Model Info", "About"],
        index=0,
    )
    st.markdown("---")
    st.markdown("➕ **Better Insights. Better Care.**")

# Helper encoding function
def encode_input(data):
    return pd.DataFrame([{
        "Age": data["Age"],
        "Gender": 1 if data["Gender"] == "Male" else 0,
        "ChestPainType": {
            "Typical Angina": 3,
            "Asymptomatic": 2,
            "Atypical Angina": 1,
            "Non-Anginal Pain": 0,
        }[data["ChestPainType"]],
        "RestingBP": data["RestingBP"],
        "Cholesterol": data["Cholesterol"],
        "FastingBS": 1 if data["FastingBS"] == "> 120 mg/dL" else 0,
        "RestingECG": {
            "Normal": 0,
            "ST-T Abnormality": 1,
            "LV Hypertrophy": 2,
        }[data["RestingECG"]],
        "MaxHR": data["MaxHR"],
        "ExerciseAngina": 1 if data["ExerciseAngina"] == "Yes" else 0,
        "Oldpeak": data["Oldpeak"],
        "Slope": {
            "Upsloping": 0,
            "Flat": 1,
            "Downsloping": 2,
        }[data["Slope"]],
    }])

# Page 1: Home (Patient Input & Prediction Results)
if page == "Home":
    col_input, col_result = st.columns([1.05, 1.15], gap="large")

    with col_input:
        st.title("🩺 Patient Information")
        st.caption("Enter the patient details to check the risk")

        age = st.number_input("Age", min_value=18, max_value=100, value=58)
        gender = st.selectbox("Gender", ["Male", "Female"])
        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"],
        )
        resting_bp = st.number_input("Resting BP (mm Hg)", min_value=80, max_value=220, value=145)
        cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=100, max_value=500, value=250)
        fasting_bs = st.selectbox("Fasting Blood Sugar", ["> 120 mg/dL", "<= 120 mg/dL"])
        resting_ecg = st.selectbox("Resting ECG", ["ST-T Abnormality", "Normal", "LV Hypertrophy"])
        max_hr = st.number_input("Max Heart Rate", min_value=60, max_value=220, value=150)
        exercise_angina = st.selectbox("Exercise Angina", ["Yes", "No"])
        oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=6.0, value=1.5, step=0.1)
        slope = st.selectbox("Slope", ["Upsloping", "Flat", "Downsloping"])

        predict_btn = st.button("💓 Predict Risk", type="primary", use_container_width=True)

    with col_result:
        st.title("📊 Prediction Results & Insights")
        if predict_btn:
            patient_data = {
                "Age": age,
                "Gender": gender,
                "ChestPainType": chest_pain,
                "RestingBP": resting_bp,
                "Cholesterol": cholesterol,
                "FastingBS": fasting_bs,
                "RestingECG": resting_ecg,
                "MaxHR": max_hr,
                "ExerciseAngina": exercise_angina,
                "Oldpeak": oldpeak,
                "Slope": slope,
            }
            encoded = encode_input(patient_data)
            prob = float(model.predict_proba(encoded)[0][1]) * 100
            pred_label = "High Risk" if prob >= 50 else "Low Risk"

            st.success("✅ Prediction Completed!")

            if pred_label == "High Risk":
                st.markdown(
                    f"""
                    <div class="risk-high">
                        <h3 style="color:#d90429; margin:0;">❤️ High Risk of Heart Disease</h3>
                        <h2 style="margin:8px 0;">Probability: {prob:.1f}%</h2>
                        <p style="margin:0;">The patient is at high risk. Please consult a healthcare professional for further evaluation.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="risk-low">
                        <h3 style="color:#2b9348; margin:0;">💚 Low Risk of Heart Disease</h3>
                        <h2 style="margin:8px 0;">Probability: {prob:.1f}%</h2>
                        <p style="margin:0;">The patient shows a low predicted risk based on the current clinical parameters.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.progress(min(int(round(prob)), 100))

            # Key Clinical Insights (Explainable AI Rules)
            insights = []
            if resting_bp > 140:
                insights.append(f"High Blood Pressure ({resting_bp} mm Hg)")
            if cholesterol > 240:
                insights.append(f"Elevated Cholesterol ({cholesterol} mg/dL)")
            if resting_ecg == "ST-T Abnormality":
                insights.append("ST-T Abnormality in ECG")
            if exercise_angina == "Yes":
                insights.append("Presence of Exercise Angina")
            if fasting_bs == "> 120 mg/dL":
                insights.append("Elevated Fasting Blood Sugar (> 120 mg/dL)")
            if oldpeak >= 1.5:
                insights.append(f"Elevated ST Depression / Oldpeak ({oldpeak})")
            if not insights:
                insights.append("Most vitals are within standard clinical thresholds.")

            st.markdown('<div class="insight-box"><h4>💡 Key Insights</h4><ul>' + "".join(f"<li>{i}</li>" for i in insights) + "</ul></div>", unsafe_allow_html=True)

            # Feature Importance Chart
            st.markdown("#### 📊 Feature Importance")
            importances = pd.Series(model.feature_importances_, index=encoded.columns)
            top_imp = (importances.sort_values(ascending=False).head(5) * 100).round(1)
            fig_imp = px.bar(
                x=top_imp.values[::-1],
                y=top_imp.index[::-1],
                orientation="h",
                text=[f"{v}%" for v in top_imp.values[::-1]],
                labels={"x": "Importance (%)", "y": "Feature"},
                color_discrete_sequence=["#2b7fff"],
            )
            fig_imp.update_layout(height=280, margin=dict(l=10, r=20, t=10, b=10))
            st.plotly_chart(fig_imp, use_container_width=True)

            # Save to session history
            record = dict(patient_data)
            record["Risk Probability (%)"] = round(prob, 1)
            record["Prediction"] = pred_label
            st.session_state.history.insert(0, record)
        else:
            st.info("Fill out the patient details on the left and click **Predict Risk** to view the ML prediction and explainable insights.")

# Page 2: Analytics Dashboard
elif page == "Dashboard":
    st.title("📊 Analytics Dashboard")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="metric-card"><h4>👥 Total Patients</h4><h2>{metrics["total_patients"]:,}</h2></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card" style="background:#e6f7ed; border-color:#b7ebc9;"><h4>✅ Low Risk</h4><h2 style="color:#2b9348;">{metrics["low_risk_pct"]}%</h2></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card" style="background:#ffe5e5; border-color:#ffcccc;"><h4>⚠️ High Risk</h4><h2 style="color:#d90429;">{metrics["high_risk_pct"]}%</h2></div>', unsafe_allow_html=True)

    st.markdown("---")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Risk Distribution")
        dist_df = pd.DataFrame({
            "Risk Category": ["Low Risk", "High Risk"],
            "Percentage": [metrics["low_risk_pct"], metrics["high_risk_pct"]],
        })
        fig_donut = px.pie(
            dist_df,
            values="Percentage",
            names="Risk Category",
            hole=0.55,
            color="Risk Category",
            color_discrete_map={"Low Risk": "#4a89f3", "High Risk": "#f25c66"},
        )
        fig_donut.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    with chart_col2:
        st.subheader("🏆 Model Performance")
        perf_df = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
            "Score (%)": [metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1_score"]],
        })
        fig_perf = px.bar(
            perf_df,
            x="Metric",
            y="Score (%)",
            text=[f"{v:.1f}%" for v in perf_df["Score (%)"]],
            color="Metric",
            color_discrete_sequence=["#0d6efd", "#19c37d", "#8b5cf6", "#f59e0b"],
        )
        fig_perf.update_layout(yaxis_range=[0, 110], showlegend=False, height=340, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_perf, use_container_width=True)

    st.success("✅ Model is performing well for clinical decision support.")

# Page 3: Patient History
elif page == "Patient History":
    st.title("🕒 Patient History")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)
    else:
        st.info("No predictions made in this session yet. Go to **Home** to run a patient risk assessment.")

# Page 4: Model Info
elif page == "Model Info":
    st.title("ℹ️ Model Information")
    st.write(
        """
        - **Algorithm:** Random Forest Classifier (`n_estimators=200`, `max_depth=8`, `class_weight='balanced'`)
        - **Dataset Size:** 1,000 synthetic patient records modeled on standard cardiovascular risk features
        - **Features Used:** Age, Gender, Chest Pain Type, Resting BP, Cholesterol, Fasting Blood Sugar, Resting ECG, Max Heart Rate, Exercise Angina, Oldpeak, Slope
        - **Evaluation Metrics:**
        """
    )
    st.json(metrics)

# Page 5: About
elif page == "About":
    st.title("🏥 About AI-Based Clinical Decision Support System")
    st.write(
        """
        This project explores how Artificial Intelligence and Machine Learning can support healthcare professionals in making informed clinical decisions while keeping clinicians at the center of care.

        **Disclaimer:** This application is for educational and portfolio demonstration purposes only. It is not a medical device and must not be used for real-world clinical diagnosis or treatment.
        """
    )
