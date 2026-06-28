import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(__file__)

# Load model
model = joblib.load(os.path.join(BASE_DIR, "carbon_model.pkl"))

# Load encoders
encoders = joblib.load(os.path.join(BASE_DIR, "label_encoders.pkl"))


def predict_carbon(data):

    df = pd.DataFrame([data])

    # Encode categorical columns
    for column in encoders:
        df[column] = encoders[column].transform(df[column])

    prediction = model.predict(df)

    return round(float(prediction[0]), 2)


