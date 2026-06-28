import os
import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ==========================
# Base Directory
# ==========================
BASE_DIR = os.path.dirname(__file__)

# ==========================
# Dataset Path
# ==========================
DATASET_PATH = os.path.join(
    os.path.dirname(BASE_DIR),
    "dataset",
    "eco_optimizer_individual_daily_carbon1.csv"
)

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv(DATASET_PATH)

print("=" * 50)
print("Dataset Loaded Successfully")
print("=" * 50)
print("Original Shape:", df.shape)

# ==========================
# Remove Missing Values
# ==========================
df.dropna(inplace=True)

# ==========================
# Remove Duplicate Rows
# ==========================
df.drop_duplicates(inplace=True)

print("Shape after Cleaning:", df.shape)

# ==========================
# Drop Unnecessary Column
# ==========================
if "date" in df.columns:
    df.drop("date", axis=1, inplace=True)

# ==========================
# Encode Categorical Columns
# ==========================
label_encoders = {}

# Works with both object and string columns
categorical_columns = df.select_dtypes(
    include=["object", "string"]
).columns

for column in categorical_columns:

    encoder = LabelEncoder()

    df[column] = encoder.fit_transform(df[column])

    label_encoders[column] = encoder

# Save Encoders
joblib.dump(
    label_encoders,
    os.path.join(BASE_DIR, "label_encoders.pkl")
)

print("Label Encoders Saved")

# ==========================
# Features & Target
# ==========================
X = df.drop("total_daily_co2_kg", axis=1)

y = df["total_daily_co2_kg"]

# ==========================
# Train-Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================
# Save Processed Data
# ==========================
joblib.dump(
    X_train,
    os.path.join(BASE_DIR, "X_train.pkl")
)

joblib.dump(
    X_test,
    os.path.join(BASE_DIR, "X_test.pkl")
)

joblib.dump(
    y_train,
    os.path.join(BASE_DIR, "y_train.pkl")
)

joblib.dump(
    y_test,
    os.path.join(BASE_DIR, "y_test.pkl")
)

print("Training Data Saved")
print("Testing Data Saved")

print("=" * 50)
print("Preprocessing Completed Successfully!")
print("=" * 50)

print("Training Samples :", X_train.shape)
print("Testing Samples  :", X_test.shape)