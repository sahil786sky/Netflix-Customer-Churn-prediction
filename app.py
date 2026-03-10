from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("churn_model.pkl")
encoders = joblib.load("label_encoders.pkl")

# columns that should NOT be encoded
numeric_columns = [
    "customer_id",
    "age",
    "watch_hours",
    "last_login_days",
    "monthly_fee",
    "number_of_profiles",
    "avg_watch_time_per_day"
]

@app.route("/", methods=["GET"])
def home():
    return "Churn Prediction API is running. Use POST /predict"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    df = pd.DataFrame([data])

    # Apply label encoders only to categorical columns, not numeric ones
    for col, encoder in encoders.items():
        if col in numeric_columns:
            continue
        if col in df.columns:
            df[col] = encoder.transform(df[col].astype(str))
        else:
            df[col] = 0

    # Add missing numeric columns
    for col in model.feature_names_in_:
        if col not in df.columns:
            df[col] = 0

    df = df[model.feature_names_in_]

    churn_pred = model.predict(df)[0]
    churn_prob = model.predict_proba(df)[0][1]

    return jsonify({
        "churn_prediction": int(churn_pred),
        "churn_probability": float(churn_prob)
    })


if __name__ == "__main__":
    app.run(debug=True)
