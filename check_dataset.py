
import pandas as pd

df = pd.read_csv("data/weather_daily.csv")

print("TOTAL RECORDS:", len(df))

print("\nALL COLUMN NAMES:")
for col in df.columns:
    print(col)

print("\nFIRST 5 WEATHER RECORDS:")
print(df.head().to_string(index=False))

print("\nDATA TYPES:")
print(df.dtypes)
