
import pandas as pd
import joblib

# Load trained models
models = joblib.load("weather_hmm_models.pkl")

# Load cleaned data
df = pd.read_csv("data/weather_cleaned.csv")

# Select one city for testing
city = "Chennai"

city_data = df[df["city"] == city].copy()

features = models[city]["features"]
model = models[city]["model"]
scaler = models[city]["scaler"]

# Scale weather observations
X = scaler.transform(city_data[features])

# Predict hidden states
states = model.predict(X)

city_data["Hidden_State"] = states

print("\n===== HMM STATE ANALYSIS =====")
print("City:", city)

print("\nState Counts:")
print(city_data["Hidden_State"].value_counts().sort_index())

print("\nWeather Profile of Each State:")

print(
    city_data.groupby("Hidden_State")[features].mean().round(2)
)

print("\nSTATE ANALYSIS COMPLETED!")
