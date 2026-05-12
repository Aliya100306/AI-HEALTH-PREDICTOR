from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained models
diabetes_model = pickle.load(open("model.pkl", "rb"))
heart_model = pickle.load(open("heart_model.pkl", "rb"))


# Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Diabetes Page
@app.route("/diabetes")
def diabetes():
    return render_template("diabetes.html")


# Heart Page
@app.route("/heart")
def heart():
    return render_template("heart.html")


# Health Analytics Page
@app.route("/graphs")
def graphs():
    return render_template("graphs.html")


# Diabetes Prediction
@app.route("/predict_diabetes", methods=["POST"])
def predict_diabetes():

    pregnancies = int(request.form["pregnancies"])
    glucose = int(request.form["glucose"])
    bloodpressure = int(request.form["bloodpressure"])
    bmi = float(request.form["bmi"])
    age = int(request.form["age"])

    data = [[pregnancies, glucose, bloodpressure, bmi, age]]

    prediction = diabetes_model.predict(data)

    if prediction[0] == 1:
        result = "High Risk of Diabetes"
    else:
        result = "Low Risk of Diabetes"

    return render_template("diabetes.html", prediction_text=result)


# Heart Disease Prediction
@app.route("/predict_heart", methods=["POST"])
def predict_heart():

    age = int(request.form["age"])
    cholesterol = int(request.form["cholesterol"])
    bloodpressure = int(request.form["bloodpressure"])
    heartrate = int(request.form["heartrate"])
    diabetes = int(request.form["diabetes"])

    data = [[age, cholesterol, bloodpressure, heartrate, diabetes]]

    prediction = heart_model.predict(data)

    if prediction[0] == 1:
        result = "High Risk of Heart Disease"
    else:
        result = "Low Risk of Heart Disease"

    return render_template("heart.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)