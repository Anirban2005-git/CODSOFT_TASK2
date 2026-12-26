
import pandas as pd
import joblib
import numpy as np

# Load trained model
model = joblib.load("saved_model/movie_rating_model.pkl")

print("=" * 45)
print("       MOVIE RATING PREDICTION SYSTEM")
print("=" * 45)

# Get movie details
year = float(input("Enter release year: "))
duration = float(input("Enter duration (minutes): "))

genre = input("Enter genre: ")
director = input("Enter director name: ")
actor1 = input("Enter lead actor: ")
actor2 = input("Enter second actor: ")
actor3 = input("Enter third actor: ")

# Prepare input
movie_text = (
    genre + " " + director + " " +
    actor1 + " " + actor2 + " " + actor3
)

movie = pd.DataFrame({
    "Year": [year],
    "Duration": [duration],
    "Movie_Text": [movie_text]
})

# Predict rating
prediction = model.predict(movie)[0]
prediction = np.clip(prediction, 1, 10)

print("\n" + "=" * 45)
print("          PREDICTION RESULT")
print("=" * 45)
print(f"Predicted Movie Rating: {prediction:.2f}/10")
print("=" * 45)
