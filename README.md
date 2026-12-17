# 🏥 AI-Based Clinical Decision Support System (CDSS)

An interactive Machine Learning & Explainable AI web application built with **Streamlit** and **Scikit-learn** to support healthcare professionals in assessing cardiovascular risk through data-driven insights and analytics.

## 💡 Key Features
- **Patient Data Analysis & Risk Prediction:** Clean input interface for clinical parameters (Age, Blood Pressure, Cholesterol, ECG, Max Heart Rate, Exercise Angina, Oldpeak, Slope).
- **Explainable AI Insights:** Highlights key clinical risk factors driving each prediction alongside **Feature Importance** visualizations.
- **Interactive Analytics Dashboard:** Overview of total patients analyzed, risk distribution (Low vs. High Risk), and model performance metrics (Accuracy, Precision, Recall, F1-Score).
- **Patient History Tracking:** Logs session predictions for quick clinical review.

## 🛠️ Tech Stack
- **Language:** Python
- **Machine Learning:** Scikit-learn (Random Forest Classifier)
- **Data Processing:** Pandas, NumPy
- **Web App & Visualization:** Streamlit, Plotly, Matplotlib
- **Explainability:** Feature Importance & Clinical Threshold Explanations

## 📂 Project Structure
```text
ai-clinical-decision-support-system/
├── data/                    # Generated synthetic clinical dataset
├── models/                  # Saved ML model (.pkl) and metrics (.json)
├── images/                  # Dashboard screenshots
├── app.py                   # Streamlit web application
├── train_model.py           # Data generation, training & evaluation script
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

## 🚀 How to Run Locally
```bash
# 1. Clone the repository
git clone https://github.com/Dhiviyadharsan/ai-clinical-decision-support-system.git
cd ai-clinical-decision-support-system

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model & generate sample dataset
python train_model.py

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

## ⚠️ Disclaimer
This project is built strictly for **educational and portfolio purposes** using synthetic patient data. It is not intended to replace professional medical advice, diagnosis, or treatment.
