import streamlit as st
import joblib
import pandas as pd
import os

# Load model and preprocessors
model = joblib.load(os.path.join("templates", "trained_model.pkl"))
scaler = joblib.load(os.path.join("templates", "scaler.pkl"))
encoders = joblib.load(os.path.join("templates", "encoders.pkl"))

FEATURES = [
    "Age", "Family_history", "BP_Systolic", "BP_Diastolic",
    "HbA1c", "BMI", "Glucose_SD", "Triglycerides",
    "Microalbuminuria", "Tobacco_Use", "Alcohol_intake"
]

st.title("Diabetic Retinopathy Advanced Screening")

st.header("Enter Patient Information")
age = st.number_input("Age", min_value=1, max_value=120, value=30)
family = st.selectbox("Family History", ["No", "Yes"])
bp = st.text_input("Blood Pressure (Systolic/Diastolic)", "120/80")
hba1c = st.number_input("HbA1c (%)", min_value=0.0, max_value=20.0, value=5.5)
bmi = st.number_input("BMI", min_value=0.0, max_value=60.0, value=22.0)
gsd = st.number_input("Glucose SD", min_value=0.0, max_value=500.0, value=100.0)
trig = st.number_input("Triglycerides", min_value=0.0, max_value=1000.0, value=150.0)
micro = st.number_input("Microalbuminuria", min_value=0.0, max_value=1000.0, value=10.0)
smk = st.selectbox("Tobacco Use", ["No", "Yes"])
alc = st.selectbox("Alcohol Intake", ["No", "Yes"])

if st.button("Predict"):
    try:
        sys_bp, dia_bp = map(float, bp.split("/"))
        user_df = pd.DataFrame([{
            "Age": age,
            "Family_history": family,
            "BP_Systolic": sys_bp,
            "BP_Diastolic": dia_bp,
            "HbA1c": hba1c,
            "BMI": bmi,
            "Glucose_SD": gsd,
            "Triglycerides": trig,
            "Microalbuminuria": micro,
            "Tobacco_Use": smk,
            "Alcohol_intake": alc
        }])
        # Encode categorical features
        for col, le in encoders.items():
            val = user_df.at[0, col]
            if val not in le.classes_:
                val = le.classes_[0]
            user_df[col] = le.transform([val])
        # Scale input
        user_scaled = scaler.transform(user_df[FEATURES])
        # Make prediction
        pred = model.predict(user_scaled)[0]
        proba_all = model.predict_proba(user_scaled)[0]
        # Risk estimation
        if pred < len(proba_all) - 1:
            higher_probs = proba_all[pred + 1:]
            base_risk = sum(higher_probs) / (1 - proba_all[pred]) if proba_all[pred] < 1 else sum(higher_probs)
            clinical_weight = 1.0
            if hba1c > 7.0: clinical_weight += 0.5
            if smk == "Yes": clinical_weight += 0.3
            if bmi > 25: clinical_weight += 0.2
            risk = min(round(base_risk * clinical_weight * 100, 1), 100.0)
        else:
            risk = 0.0
        tier = (
            "low" if risk < 30
            else "moderate" if risk < 60
            else "high"
        )
        st.success(f"Stage: {pred}")
        st.info(f"Diagnosis: {'No Retinopathy' if pred == 0 else f'Retinopathy Stage {pred}'}")
        st.warning(f"Risk: {risk}% ({tier} chance of progression)")
    except Exception as e:
        st.error(f"Error: {e}")

st.header("Batch Analyze CSV")
if st.button("Analyze retinopathy_augmented.csv"):
    try:
        df = pd.read_csv(os.path.join("templates", "retinopathy_augmented.csv"))
        # Prepare features
        if "Blood_Pressure" in df.columns and ("BP_Systolic" not in df.columns or "BP_Diastolic" not in df.columns):
            df[["BP_Systolic", "BP_Diastolic"]] = df["Blood_Pressure"].str.split("/", expand=True).astype(float)
        for col in FEATURES:
            if col not in df.columns:
                df[col] = 0
        df_encoded = df.copy()
        for col, le in encoders.items():
            if col in df_encoded.columns:
                df_encoded[col] = df_encoded[col].apply(lambda x: le.transform([x])[0] if x in le.classes_ else le.transform([le.classes_[0]])[0])
        X = df_encoded[FEATURES]
        X_scaled = scaler.transform(X)
        preds = model.predict(X_scaled)
        df['Predicted_Stage'] = preds
        st.dataframe(df[['Age','Family_history','BP_Systolic','BP_Diastolic','HbA1c','BMI','Glucose_SD','Triglycerides','Microalbuminuria','Tobacco_Use','Alcohol_intake','Predicted_Stage']])
        st.bar_chart(df['Predicted_Stage'].value_counts().sort_index())
        # Add summary section
        st.subheader("Summary of Patient Problems")
        stage_counts = df['Predicted_Stage'].value_counts().sort_index()
        most_common_stage = int(stage_counts.idxmax())
        st.write(f"**Most common predicted stage:** {most_common_stage}")
        st.write("**Number of patients in each stage:**")
        st.write(stage_counts)
        interpretation = {
            0: "Most patients are healthy (no retinopathy).",
            1: "Most patients have mild retinopathy.",
            2: "Most patients have moderate retinopathy.",
            3: "Most patients have severe retinopathy.",
            4: "Most patients have proliferative (very severe) retinopathy."
        }
        st.info(interpretation.get(most_common_stage, ""))
    except Exception as e:
        st.error(f"Error analyzing CSV: {e}") 