import joblib
import matplotlib.pyplot as plt

model = joblib.load("carbon_model.pkl")
X_train = joblib.load("X_train.pkl")

importance = model.feature_importances_

features = X_train.columns

plt.figure(figsize=(10,6))

plt.barh(features, importance)

plt.xlabel("Importance")

plt.title("Feature Importance")

plt.tight_layout()

plt.show()