
import os
import joblib
import numpy as np
import pandas as pd

# ==========================================
# WEATHERMIND - WEATHER FORECAST SYSTEM
# ==========================================

DATA_PATH = "data/weather_cleaned.csv"
MODEL_PATH = "weather_hmm_models.pkl"

FEATURES = [
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max"
]

# ==========================================
# LOAD DATASET
# ==========================================

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date", "city"])
df = df.sort_values(["city", "date"])

# ==========================================
# LOAD TRAINED HMM MODELS
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

models = joblib.load(MODEL_PATH)

print("\n======================================")
print("       WEATHERMIND - WEATHER FORECAST")
print("======================================")

# ==========================================
# DISPLAY AVAILABLE CITIES
# ==========================================

cities = sorted(df["city"].unique())

print("\nAVAILABLE CITIES:\n")

for i, city_name in enumerate(cities, start=1):
    print(f"{i} - {city_name}")

# ==========================================
# CITY SELECTION
# ==========================================

try:
    choice = int(input("\nSelect city number: "))

    if choice < 1 or choice > len(cities):
        raise ValueError("Invalid city number!")

    selected_city = cities[choice - 1]

except ValueError as e:
    print("Invalid input:", e)
    raise SystemExit

# ==========================================
# GET SELECTED CITY DATA
# ==========================================

city_data = df[df["city"] == selected_city].copy()

if city_data.empty:
    print("No data available for this city.")
    raise SystemExit

if selected_city not in models:
    print("Trained model not available for this city.")
    raise SystemExit

# ==========================================
# GET MODEL AND SCALER
# ==========================================

city_model = models[selected_city]

model = city_model["model"]
scaler = city_model["scaler"]
features = city_model["features"]

# Check required columns

missing_columns = [
    col for col in features
    if col not in city_data.columns
]

if missing_columns:
    print("Missing features:", missing_columns)
    raise SystemExit

city_data = city_data.dropna(subset=features)

if len(city_data) < 2:
    print("Insufficient weather records.")
    raise SystemExit

# ==========================================
# DATA PREPROCESSING
# ==========================================

X = city_data[features].values

X_scaled = scaler.transform(X)

# ==========================================
# HMM STATE PREDICTION
# ==========================================

hidden_states = model.predict(X_scaled)

# Calculate average rainfall for each state

state_rainfall = {}

for state in range(model.n_components):

    rainfall_values = city_data.loc[
        hidden_states == state,
        "precipitation_sum"
    ]

    if len(rainfall_values) > 0:
        state_rainfall[state] = rainfall_values.mean()
    else:
        state_rainfall[state] = 0.0

# ==========================================
# CLASSIFY WEATHER STATES
# ==========================================

def classify_weather(rainfall):

    if rainfall >= 5:
        return "Rainy"

    elif rainfall >= 1:
        return "Low Rain"

    else:
        return "Dry"


# Map HMM states to weather categories

state_labels = {
    state: classify_weather(rainfall)
    for state, rainfall in state_rainfall.items()
}

# ==========================================
# NEXT-DAY PROBABILITY
# ==========================================

# Probability of current hidden state

state_probabilities = model.predict_proba(X_scaled)[-1]

# Calculate next-state probabilities

next_probabilities = (
    state_probabilities @ model.transmat_
)

# Combine probabilities by weather category

labels = ["Rainy", "Low Rain", "Dry"]

weather_probabilities = {
    label: 0.0 for label in labels
}

for state, probability in enumerate(next_probabilities):

    weather_label = state_labels[state]

    weather_probabilities[weather_label] += probability

# Normalize percentages

total = sum(weather_probabilities.values())

if total > 0:
    for label in labels:
        weather_probabilities[label] = (
            weather_probabilities[label] / total
        ) * 100

# ==========================================
# FINAL PREDICTION
# ==========================================

predicted_weather = max(
    weather_probabilities,
    key=weather_probabilities.get
)

last_date = city_data["date"].max()

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n======================================")
print("       WEATHERMIND - WEATHER FORECAST")
print("======================================")

print("\nSelected City:", selected_city)

print("Last Observed Date:", last_date.strftime("%Y-%m-%d"))

print("\nNext-Day Weather Probabilities:\n")

for label in labels:

    print(
        f"{label:10}: "
        f"{weather_probabilities[label]:.2f} %"
    )

print("\n--------------------------------------")

print("Predicted Weather:", predicted_weather)

print("--------------------------------------")

print("\nPREDICTION COMPLETED SUCCESSFULLY!")

print("======================================")
