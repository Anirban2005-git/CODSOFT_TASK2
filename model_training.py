
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# Create folders
os.makedirs("outputs", exist_ok=True)
os.makedirs("saved_model", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("outputs/cleaned_movies.csv")

print("Dataset Loaded:", df.shape)

# Combine categorical information into text
df["Movie_Text"] = (
    df["Genre"].astype(str) + " " +
    df["Director"].astype(str) + " " +
    df["Actors"].astype(str)
)

# Select input features
X = df[["Year", "Duration", "Movie_Text"]]

# Target
y = df["Rating"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Preprocessing pipeline
numeric_features = ["Year", "Duration"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "text",
            TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True
            ),
            "Movie_Text"
        )
    ]
)

# Regression models
models = {
    "Ridge Regression": Ridge(alpha=10),
    
    "Decision Tree": DecisionTreeRegressor(
        max_depth=20,
        min_samples_leaf=3,
        random_state=42
    ),
    
    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=25,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42
    ),
    
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=150,
        max_depth=25,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42
    )
}

results = []
trained_models = {}

# Train and evaluate each model
for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = pipeline

    print("MAE:", round(mae, 4))
    print("MSE:", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

# Compare model results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="R2 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Select best model
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

# Save best model
joblib.dump(
    best_model,
    "saved_model/movie_rating_model.pkl"
)

# Save comparison results
results_df.to_csv(
    "outputs/model_results.csv",
    index=False
)

print("\nBest Model:", best_model_name)
print("Model saved successfully!")
print("Model training completed!")
