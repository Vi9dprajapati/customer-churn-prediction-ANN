from flask import Flask, render_template, request
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Flask app
app = Flask(__name__)

# Load saved model & scaler
model = load_model("ANN_model_of_bank_customer_churn_prediction.h5")
scaler = joblib.load("ANN_model_of_bank_customer_churn_prediction_scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Get form data
    creditscore = float(request.form["creditscore"])
    age = float(request.form["age"])
    tenure = float(request.form["tenure"])
    balance = float(request.form["balance"])
    products = float(request.form["products"])
    creditcard = int(request.form["creditcard"])
    active = int(request.form["active"])
    salary = float(request.form["salary"])
    geography = request.form["geography"]
    gender = request.form["gender"]

    # Encoding Geography
    geo_germany = 1 if geography == "Germany" else 0
    geo_spain = 1 if geography == "Spain" else 0

    # Encoding Gender
    gender_male = 1 if gender == "Male" else 0

    # Arrange input in SAME order as training
    input_data = np.array([[creditscore, age, tenure, balance, products,
                            creditcard, active, salary,
                            geo_germany, geo_spain, gender_male]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)
    probability = prediction[0][0]

    # Result
    if probability > 0.5:
        result = "Customer is likely to EXIT the bank"
    else:
        result = "Customer is NOT likely to exit the bank"

    return render_template(
        "index.html",
        prediction_text=f"{result} (Probability: {probability:.2f})"
    )


if __name__ == "__main__":
    app.run(debug=True)
