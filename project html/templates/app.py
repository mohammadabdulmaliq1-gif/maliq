#!/usr/bin/env python
# coding: utf-8

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os
import streamlit as st


app = Flask(__name__, template_folder=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'templates')))

# Load saved components
model = joblib.load("templates/trained_model.pkl")
scaler = joblib.load("templates/scaler.pkl")
encoders = joblib.load("templates/encoders.pkl")

# Define input feature order
FEATURES = [
    "Age", "Family_history", "BP_Systolic", "BP_Diastolic",
    "HbA1c", "BMI", "Glucose_SD", "Triglycerides",
    "Microalbuminuria", "Tobacco_Use", "Alcohol_intake"
]

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        form = request.form
        age = float(form["age"])
        fam = form["family"]
        bp = form["bp"].split("/")
        sys_bp = float(bp[0])
        dia_bp = float(bp[1])
        hba1c = float(form["hba1c"])
        bmi = float(form["bmi"])
        gsd = float(form["glucose"])
        trig = float(form["trig"])
        micro = float(form["micro"])
        smk = form["smoking"]
        alc = form["alcohol"]

        # Create input DataFrame
        user_df = pd.DataFrame([{
            "Age": age,
            "Family_history": fam,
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

        return render_template("index.html", result={
            "stage": pred,
            "diagnosis": "No Retinopathy" if pred == 0 else f"Retinopathy Stage {pred}",
            "risk": f"{risk}% ({tier} chance of progression)"
        })
    return render_template("index.html")

@app.route("/project.html")
def form():
    return render_template("index.html")

@app.route("/predict-tabular", methods=["POST"])
def predict_tabular():
    form = request.form

    # Read form inputs (match field names from index.html)
    age = float(form["age"])
    bp = form["bp"].split("/")
    sys_bp = float(bp[0])
    dia_bp = float(bp[1])
    hba1c = float(form["hba1c"])
    bmi = float(form["bmi"])
    gsd = float(form["glucose"])
    trig = float(form["trig"])
    micro = float(form["micro"])
    fam = form["family"]
    smk = form["smoking"]
    alc = form.get("alcohol", "No")  # Optional
    # eyeSide and scan are not used in the model

    # Create input DataFrame
    user_df = pd.DataFrame([{
        "Age": age,
        "Family_history": fam,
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

    return f"""
    <h2>Prediction Result</h2>
    <p><b>Stage:</b> {pred}</p>
    <p><b>Diagnosis:</b> {'No Retinopathy' if pred == 0 else f'Retinopathy Stage {pred}'}</p>
    <p><b>Risk:</b> {risk}% ({tier} chance of progression)</p>
    <a href='/'>Back to Home</a>
    """

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        # Extract and map fields from JSON
        user_df = pd.DataFrame([{
            "Age": data.get("Age", 0),
            "Family_history": data.get("Family_history", "No"),
            "BP_Systolic": data.get("BP_Systolic", 0),
            "BP_Diastolic": data.get("BP_Diastolic", 0),
            "HbA1c": data.get("HbA1c", 0),
            "BMI": data.get("BMI", 0),
            "Glucose_SD": data.get("Glucose_SD", 0),
            "Triglycerides": data.get("Triglycerides", 0),
            "Microalbuminuria": data.get("Microalbuminuria", 0),
            "Tobacco_Use": data.get("Tobacco_Use", "No"),
            "Alcohol_intake": data.get("Alcohol_intake", "No")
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
        hba1c = user_df.at[0, "HbA1c"]
        smk = data.get("Tobacco_Use", "No")
        bmi = user_df.at[0, "BMI"]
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
        return jsonify({
            "stage": int(pred),
            "diagnosis": "No Retinopathy" if pred == 0 else f"Retinopathy Stage {pred}",
            "risk": risk,
            "tier": tier
        })
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route("/analyze-csv")
def analyze_csv():
    try:
        csv_path = os.path.join("templates", "retinopathy_augmented.csv")
        df = pd.read_csv(csv_path)
        # Prepare features for prediction (matching model input)
        features = [
            "Age", "Family_history", "BP_Systolic", "BP_Diastolic",
            "HbA1c", "BMI", "Glucose_SD", "Triglycerides",
            "Microalbuminuria", "Tobacco_Use", "Alcohol_intake"
        ]
        # If needed, convert BP from string to systolic/diastolic
        if "Blood_Pressure" in df.columns and ("BP_Systolic" not in df.columns or "BP_Diastolic" not in df.columns):
            df[["BP_Systolic", "BP_Diastolic"]] = df["Blood_Pressure"].str.split("/", expand=True).astype(float)
        # Ensure all required columns exist
        for col in features:
            if col not in df.columns:
                df[col] = 0
        # Encode categorical features
        df_encoded = df.copy()
        for col, le in encoders.items():
            if col in df_encoded.columns:
                df_encoded[col] = df_encoded[col].apply(lambda x: le.transform([x])[0] if x in le.classes_ else le.transform([le.classes_[0]])[0])
        # Scale features
        X = df_encoded[features]
        X_scaled = scaler.transform(X)
        # Predict
        preds = model.predict(X_scaled)
        # Add predictions to DataFrame
        df['Predicted_Stage'] = preds
        # Count per stage
        stage_counts = df['Predicted_Stage'].value_counts().sort_index().to_dict()
        # Render as HTML table
        table_html = df[['Age','Family_history','BP_Systolic','BP_Diastolic','HbA1c','BMI','Glucose_SD','Triglycerides','Microalbuminuria','Tobacco_Use','Alcohol_intake','Predicted_Stage']].to_html(index=False)
        summary_html = '<h2>CSV Analysis Summary</h2>'
        summary_html += '<ul>' + ''.join([f'<li>Stage {k}: {v} patients</li>' for k,v in stage_counts.items()]) + '</ul>'
        summary_html += '<h3>Detailed Predictions</h3>' + table_html
        return summary_html
    except Exception as e:
        return f"<b>Error analyzing CSV:</b> {str(e)}"

def streamlit_app():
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
        except Exception as e:
            st.error(f"Error analyzing CSV: {e}")

if __name__ == "__main__":
    streamlit_app()


# In[ ]:





# In[ ]:




