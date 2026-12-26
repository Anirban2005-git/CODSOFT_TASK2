
import pandas as pd

# Load prediction results
df = pd.read_csv("outputs/all_movie_predictions.csv")

print("\n" + "=" * 65)
print("           MOVIE RATING PREDICTION SYSTEM")
print("=" * 65)

print(f"\nTotal Movies Predicted: {len(df)}")
print(f"Average Predicted Rating: {df['Predicted_Rating'].mean():.2f}/10")

print("\nTOP 10 MOVIES BY PREDICTED RATING")
print("-" * 65)

top_movies = df.nlargest(10, "Predicted_Rating")

print(top_movies[
    ["Year", "Genre", "Director", "Predicted_Rating"]
].to_string(index=False))

print("\nBOTTOM 10 MOVIES BY PREDICTED RATING")
print("-" * 65)

bottom_movies = df.nsmallest(10, "Predicted_Rating")

print(bottom_movies[
    ["Year", "Genre", "Director", "Predicted_Rating"]
].to_string(index=False))

print("\nPROJECT SUMMARY")
print("-" * 65)
print("Model: Extra Trees Regressor")
print("Dataset: IMDb India Movies")
print("Evaluation R2 Score: 0.2862")
print("MAE: 0.8935")
print("RMSE: 1.1520")

print("\nAll results displayed successfully!")
print("=" * 65)
