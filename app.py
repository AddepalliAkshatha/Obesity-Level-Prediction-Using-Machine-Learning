from flask import Flask, render_template, request, jsonify
import joblib, pandas as pd, numpy as np
import os

app = Flask(__name__)
MODEL_DIR = "models"

models = {
    "XGBoost": joblib.load(os.path.join(MODEL_DIR, "xgboost_pipeline.pkl")),
    "Random Forest": joblib.load(os.path.join(MODEL_DIR, "random_forest_pipeline.pkl")),
    "SVM": joblib.load(os.path.join(MODEL_DIR, "svm_pipeline.pkl")),
}
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))

FEATURES = [
    "Age", "Gender", "Height", "Weight", "CALC", "FAVC", "FCVC", "NCP",
    "SCC", "SMOKE", "family_history_with_overweight", "CH2O", "FAF",
    "TUE", "CAEC", "MTRANS", "BMI"
]
NUMERIC = {"Age","Height","Weight","FCVC","NCP","CH2O","FAF","TUE","BMI"}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        height = float(data["Height"])
        weight = float(data["Weight"])
        if height <= 0 or weight <= 0:
            return jsonify({"error": "Height and weight must be greater than zero."}), 400

        row = {}
        for feature in FEATURES:
            if feature not in data and feature != "BMI":
                return jsonify({"error": f"Missing field: {feature}"}), 400
            row[feature] = float(data[feature]) if feature in NUMERIC and feature != "BMI" else data.get(feature)
        row["BMI"] = weight / (height ** 2)

        X = pd.DataFrame([row], columns=FEATURES)
        predictions, confidence = {}, {}

        for name, model in models.items():
            p = model.predict(X)[0]
            predictions[name] = label_encoder.inverse_transform([int(p)])[0]
            if hasattr(model, "predict_proba"):
                confidence[name] = round(float(np.max(model.predict_proba(X)[0]) * 100), 2)

        weights = {"XGBoost": 3, "Random Forest": 2, "SVM": 1}
        scores = {int(i): 0.0 for i in range(len(label_encoder.classes_))}
        for name, model in models.items():
            probs = model.predict_proba(X)[0]
            classes = model.named_steps["classifier"].classes_
            for cls, prob in zip(classes, probs):
                scores[int(cls)] += weights[name] * float(prob)

        ensemble = label_encoder.inverse_transform([max(scores, key=scores.get)])[0]
        return jsonify({
            "ensemble_prediction": ensemble,
            "model_predictions": predictions,
            "confidence": confidence,
            "bmi": round(row["BMI"], 2)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
