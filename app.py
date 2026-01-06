from flask import Flask, render_template, request, send_file
import pandas as pd
import numpy as np
import joblib
from io import BytesIO
import os
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

MODEL_PATH = os.path.join("models", "risklens_model.pkl")
SCALER_PATH = os.path.join("models", "scaler.pkl")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

FEATURE_NAMES = ["Income", "Loan Amount", "Interest Rate", "Employment Length", "Credit History Length"]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/form")
def form():
    return render_template("predict_single.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/predict", methods=["POST"])
def predict_single():
    vals = [float(x) for x in request.form.values()]
    arr = np.array(vals).reshape(1, -1)

    arr_scaled = scaler.transform(arr)

    pred = model.predict(arr_scaled)[0]
    prob = model.predict_proba(arr_scaled)[0][1] * 100

    risk_label = "High Default Risk" if pred == 1 else "Low Default Risk"

    importances = model.feature_importances_
    contribution_scores = importances * arr.ravel()

    explanation = list(zip(FEATURE_NAMES, contribution_scores))
    explanation_sorted = sorted(explanation, key=lambda x: abs(x[1]), reverse=True)

    return render_template(
        "explain.html",
        risk=risk_label,
        probability=f"{prob:.2f}%",
        rows=explanation_sorted
    )

@app.route("/batch")
def batch_page():
    return render_template("batch_upload.html")

@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    file = request.files["file"]
    df = pd.read_csv(file)

    df = df.copy()

    # --- STEP 1: keep only first 5 expected columns ---
    df = df.iloc[:, :5]

    # rename columns safely for consistency
    df.columns = FEATURE_NAMES

    # --- STEP 2: convert numerics, encode text values if needed ---
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col], errors="raise")
            except:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))

    df = df.dropna()

    # --- STEP 3: scale same as training ---
    X_scaled = scaler.transform(df.values)

    # --- STEP 4: predict ---
    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)[:, 1] * 100

    df["Risk_Label"] = ["High Risk" if p == 1 else "Low Risk" for p in preds]
    df["Default_Probability"] = probs

    output = BytesIO()
    df.to_csv(output, index=False)
    output.seek(0)

    return send_file(output, mimetype="text/csv", as_attachment=True, download_name="risklens_batch_predictions.csv")

if __name__ == "__main__":
    app.run(debug=True)
