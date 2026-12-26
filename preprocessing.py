
import pandas as pd
import numpy as np
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("IMDb Movies India.csv", encoding="latin1")

print("Original Dataset:", df.shape)

# 1. Remove duplicate records
df.drop_duplicates(inplace=True)

# 2. Remove rows without target rating
df.dropna(subset=["Rating"], inplace=True)

# 3. Clean Year
df["Year"] = pd.to_numeric(
    df["Year"].astype(str).str.extract(r"(\d{4})")[0],
    errors="coerce"
)

# 4. Clean Duration
df["Duration"] = pd.to_numeric(
    df["Duration"].astype(str).str.extract(r"(\d+)")[0],
    errors="coerce"
)

# 5. Clean Votes
df["Votes"] = pd.to_numeric(
    df["Votes"].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

# 6. Fill missing numerical values
df["Year"] = df["Year"].fillna(df["Year"].median())
df["Duration"] = df["Duration"].fillna(df["Duration"].median())
df["Votes"] = df["Votes"].fillna(df["Votes"].median())

# 7. Fill missing categorical values
categorical_columns = [
    "Genre", "Director", "Actor 1", "Actor 2", "Actor 3"
]

for col in categorical_columns:
    df[col] = df[col].fillna("Unknown")

# 8. Create combined actor feature
df["Actors"] = (
    df["Actor 1"] + " " +
    df["Actor 2"] + " " +
    df["Actor 3"]
)

# 9. Select useful columns
features = [
    "Year", "Duration", "Votes",
    "Genre", "Director", "Actors"
]

target = "Rating"

# 10. Save cleaned dataset
df[features + [target]].to_csv(
    "outputs/cleaned_movies.csv",
    index=False
)

print("\nCleaned Dataset Shape:", df.shape)

print("\nMissing Values After Cleaning:")
print(df[features + [target]].isnull().sum())

print("\nFinal Features:")
print(features)

print("\nPreprocessing completed successfully!")
