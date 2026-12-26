
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("IMDb Movies India.csv", encoding="latin1")

# Keep only movies with available ratings
movies = df.dropna(subset=["Rating"]).copy()

# Convert columns into numeric format
movies["Year"] = pd.to_numeric(
    movies["Year"].str.extract(r"(\d{4})")[0],
    errors="coerce"
)

movies["Votes"] = pd.to_numeric(
    movies["Votes"].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

print("Total rated movies:", len(movies))
print("\nRating Statistics:")
print(movies["Rating"].describe())

# 1. Rating Distribution
plt.figure(figsize=(8, 5))
sns.histplot(movies["Rating"], bins=20, kde=True)
plt.title("Distribution of Movie Ratings")
plt.xlabel("IMDb Rating")
plt.ylabel("Number of Movies")
plt.savefig("outputs/rating_distribution.png")
plt.show()

# 2. Top 10 Genres
genres = movies["Genre"].dropna().str.split(",").explode().str.strip()
top_genres = genres.value_counts().head(10)

plt.figure(figsize=(10, 5))
sns.barplot(x=top_genres.values, y=top_genres.index)
plt.title("Top 10 Movie Genres")
plt.xlabel("Number of Movies")
plt.ylabel("Genre")
plt.savefig("outputs/top_genres.png")
plt.show()

# 3. Top 10 Directors
top_directors = movies["Director"].value_counts().head(10)

plt.figure(figsize=(10, 5))
sns.barplot(x=top_directors.values, y=top_directors.index)
plt.title("Top 10 Directors by Movie Count")
plt.xlabel("Number of Movies")
plt.ylabel("Director")
plt.savefig("outputs/top_directors.png")
plt.show()

# 4. Votes vs Rating
vote_data = movies.dropna(subset=["Votes", "Rating"])

plt.figure(figsize=(8, 5))
sns.scatterplot(data=vote_data, x="Votes", y="Rating", alpha=0.5)
plt.xscale("log")
plt.title("IMDb Votes vs Movie Rating")
plt.xlabel("Votes (Log Scale)")
plt.ylabel("Rating")
plt.savefig("outputs/votes_vs_rating.png")
plt.show()

# 5. Movies Released Per Year
year_counts = movies["Year"].dropna().value_counts().sort_index()

plt.figure(figsize=(12, 5))
plt.plot(year_counts.index, year_counts.values)
plt.title("Movies Released Per Year")
plt.xlabel("Release Year")
plt.ylabel("Number of Movies")
plt.savefig("outputs/movies_per_year.png")
plt.show()

print("\nEDA completed successfully!")
print("Charts saved inside outputs folder.")
