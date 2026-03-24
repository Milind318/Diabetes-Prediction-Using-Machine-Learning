from flask import Flask, request, jsonify
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open("diabetes_model.pkl", "rb"))

@app.route("/")
def home():
    return "Diabetes Prediction API is Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    features = [
    data.get("Pregnancies", 0),
    data.get("Glucose", 0),
    data.get("BloodPressure", 0),
    data.get("SkinThickness", 0),
    data.get("Insulin", 0),
    data.get("BMI", 0),
    data.get("DiabetesPedigreeFunction", 0),
    data.get("Age", 0)
    ]


    prediction = model.predict([features])

    result = "Diabetic" if prediction[0] == 1 else "Non-Diabetic"

    return jsonify({
    "prediction": result
    })


if __name__ == "__main__":
    app.run(debug=True)

