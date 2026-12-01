
import pandas as pd

# Load dataset
df = pd.read_csv("data/weather_daily.csv")

# Convert date
df["date"] = pd.to_datetime(df["date"])

# Select important weather features
features = [
    "date",
    "city",
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max"
]

# Keep required columns
df = df[features].copy()

# Sort by city and date
df = df.sort_values(["city", "date"])

# Check missing values
print("Missing values:")
print(df.isnull().sum())

# Remove rows with missing required values
df = df.dropna(subset=features[2:])

# Save cleaned dataset
df.to_csv("data/weather_cleaned.csv", index=False)

print("\nCleaned dataset shape:", df.shape)
print("Cities:", df["city"].nunique())

print("\nCleaned dataset saved successfully!")
