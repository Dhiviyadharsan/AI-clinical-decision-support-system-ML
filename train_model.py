import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

def generate_synthetic_data(n_samples=1000, random_state=42):
    rng = np.random.default_rng(random_state)
    age = rng.integers(29, 77, size=n_samples)
    gender = rng.choice(["Male", "Female"], size=n_samples, p=[0.65, 0.35])
    chest_pain = rng.choice(
        ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"],
        size=n_samples,
        p=[0.30, 0.20, 0.25, 0.25],
    )
    resting_bp = rng.integers(94, 180, size=n_samples)
    cholesterol = rng.integers(140, 360, size=n_samples)
    fasting_bs = rng.choice(["<= 120 mg/dL", "> 120 mg/dL"], size=n_samples, p=[0.75, 0.25])
    resting_ecg = rng.choice(
        ["Normal", "ST-T Abnormality", "LV Hypertrophy"],
        size=n_samples,
        p=[0.50, 0.35, 0.15],
    )
    max_hr = rng.integers(90, 200, size=n_samples)
    exercise_angina = rng.choice(["No", "Yes"], size=n_samples, p=[0.65, 0.35])
    oldpeak = np.round(rng.uniform(0.0, 4.0, size=n_samples), 1)
    slope = rng.choice(["Upsloping", "Flat", "Downsloping"], size=n_samples, p=[0.45, 0.40, 0.15])

    # Clinical risk score formula
    risk_score = (
        (age > 55).astype(int) * 1.2
        + (chest_pain == "Typical Angina").astype(int) * 2.0
        + (resting_bp > 140).astype(int) * 1.0
        + (cholesterol > 240).astype(int) * 0.9
        + (fasting_bs == "> 120 mg/dL").astype(int) * 0.7
        + (resting_ecg == "ST-T Abnormality").astype(int) * 0.8
        + (max_hr < 130).astype(int) * 1.1
        + (exercise_angina == "Yes").astype(int) * 1.8
        + (oldpeak >= 1.5).astype(int) * 1.4
        + (slope == "Flat").astype(int) * 0.6
        + rng.normal(0, 0.8, size=n_samples)
    )
    target = (risk_score > np.percentile(risk_score, 62.5)).astype(int)

    df = pd.DataFrame({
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
        "Target": target,
    })
    return df

def preprocess(df):
    mappings = {
        "Gender": {"Male": 1, "Female": 0},
        "ChestPainType": {
            "Typical Angina": 3,
            "Asymptomatic": 2,
            "Atypical Angina": 1,
            "Non-Anginal Pain": 0,
        },
        "FastingBS": {"> 120 mg/dL": 1, "<= 120 mg/dL": 0},
        "RestingECG": {"Normal": 0, "ST-T Abnormality": 1, "LV Hypertrophy": 2},
        "ExerciseAngina": {"No": 0, "Yes": 1},
        "Slope": {"Upsloping": 0, "Flat": 1, "Downsloping": 2},
    }
    df_enc = df.copy()
    for col, mapping in mappings.items():
        df_enc[col] = df_enc[col].map(mapping)
    return df_enc

if __name__ == "__main__":
    df = generate_synthetic_data(n_samples=1000)
    df.to_csv("data/heart_disease_sample.csv", index=False)

    df_enc = preprocess(df)
    X = df_enc.drop(columns=["Target"])
    y = df_enc["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 1),
        "precision": round(float(precision_score(y_test, y_pred)) * 100, 1),
        "recall": round(float(recall_score(y_test, y_pred)) * 100, 1),
        "f1_score": round(float(f1_score(y_test, y_pred)) * 100, 1),
        "total_patients": int(len(df)),
        "low_risk_pct": round(float((df["Target"] == 0).mean() * 100), 1),
        "high_risk_pct": round(float((df["Target"] == 1).mean() * 100), 1),
    }

    joblib.dump(model, "models/cdss_model.pkl")
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Training completed successfully!")
    print(json.dumps(metrics, indent=2))
