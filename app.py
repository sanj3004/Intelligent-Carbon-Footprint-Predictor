from flask import Flask, render_template, request

from model.predictor import predict_carbon
from ai.gemini import generate_suggestions

app = Flask(__name__)


# -------------------- Home --------------------

@app.route("/")
def home():
    return render_template("index.html")


# -------------------- Prediction --------------------

@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "POST":

        # Get data from HTML form
        data = {

            "role": request.form["role"],

            "program": request.form["program"],

            "transport_mode": request.form["transport_mode"],

            "distance_km": float(request.form["distance_km"]),

            "travel_energy_kwh": float(request.form["travel_energy_kwh"]),

            "travel_co2_kg": float(request.form["travel_co2_kg"]),

            "personal_computer_kwh": float(request.form["personal_computer_kwh"]),

            "personal_computer_co2_kg": float(request.form["personal_computer_co2_kg"]),

            "students_trained": int(request.form["students_trained"]),

            "lab_energy_kwh": float(request.form["lab_energy_kwh"])

        }

        # Predict Carbon Footprint
        prediction = predict_carbon(data)

        prediction = round(prediction, 2)

        # Generate AI Suggestions
        suggestions = generate_suggestions(data, prediction)

        # Emission Level
        if prediction < 5:

            level = "Low"

            color = "success"

        elif prediction < 10:

            level = "Moderate"

            color = "warning"

        else:

            level = "High"

            color = "danger"

        # Progress Bar Percentage
        # Assuming 20 kg/day is the maximum expected footprint
        percentage = min(int((prediction / 20) * 100), 100)

        # Breakdown
        travel = data["travel_co2_kg"]

        computer = data["personal_computer_co2_kg"]

        lab = data["lab_energy_kwh"]

        return render_template(

            "result.html",

            prediction=prediction,

            suggestions=suggestions,

            level=level,

            color=color,

            percentage=percentage,

            travel=travel,

            computer=computer,

            lab=lab

        )

    # Show prediction form
    return render_template("predict.html")


# -------------------- Dashboard --------------------

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# -------------------- About --------------------

@app.route("/about")
def about():
    return render_template("about.html")


# -------------------- Run App --------------------

if __name__ == "__main__":
    app.run(debug=True)