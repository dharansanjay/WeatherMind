
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM

# Load cleaned dataset
df = pd.read_csv("data/weather_cleaned.csv")

# Select weather features
features = [
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max"
]

# Store trained models
models = {}

# Train separate model for each city
for city in df["city"].unique():

    city_data = df[df["city"] == city].copy()
    city_data = city_data.sort_values("date")

    X = city_data[features].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Gaussian HMM
    model = GaussianHMM(
        n_components=3,
        covariance_type="diag",
        n_iter=100,
        random_state=42
    )

    model.fit(X_scaled)

    # Save model and scaler
    models[city] = {
        "model": model,
        "scaler": scaler,
        "features": features
    }

    print(f"Trained successfully: {city}")

# Save all city models
joblib.dump(models, "weather_hmm_models.pkl")

print("\n================================")
print("ALL CITY MODELS TRAINED!")
print("Total cities:", len(models))
print("================================")
