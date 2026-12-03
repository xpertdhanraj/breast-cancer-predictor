import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

import train

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(train.OUT, "model.joblib")
FORM_FEATURES = ["mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
                 "mean compactness", "mean concavity", "mean concave points", "mean symmetry", "mean fractal dimension"]


def create_app():
    if not os.path.exists(MODEL_PATH):
        train.main(verbose=False)
    bundle = joblib.load(MODEL_PATH)
    with open(os.path.join(train.OUT, "metrics.json")) as f:
        metrics = json.load(f)
    samples = pd.read_csv(os.path.join(train.OUT, "test_samples.csv"))
    model, features, medians = bundle["model"], bundle["features"], bundle["medians"]

    app = Flask(__name__)

    def predict_one(values):
        row = {f: float(values.get(f, medians[f])) for f in features}
        X = pd.DataFrame([row], columns=features)
        label = int(model.predict(X)[0])
        score = float(model.decision_function(X)[0]) if hasattr(model, "decision_function") else None
        return {"prediction": "Malignant" if label == 1 else "Benign", "malignant": bool(label), "decision_score": score}

    @app.get("/")
    def index():
        return render_template("index.html", metrics=metrics, form_features=FORM_FEATURES, medians=medians)

    @app.get("/api/sample")
    def sample():
        row = samples.sample(1).iloc[0]
        return jsonify({"features": {f: float(row[f]) for f in features}, "actual": "Malignant" if row["actual_malignant"] else "Benign"})

    @app.post("/api/predict")
    def predict():
        data = request.get_json(silent=True) or {}
        values = data.get("features", {})
        unknown = set(values) - set(features)
        if unknown:
            return jsonify({"error": f"Unknown features: {sorted(unknown)}"}), 400
        try:
            return jsonify(predict_one(values))
        except (TypeError, ValueError):
            return jsonify({"error": "All feature values must be numbers."}), 400

    @app.get("/artifacts/<path:name>")
    def artifacts(name):
        return send_from_directory(train.OUT, name)

    @app.get("/api/metrics")
    def get_metrics():
        return jsonify(metrics)

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
