# 🎬 Movie Rating Prediction Using Python

## 📌 Project Overview

Movie Rating Prediction is a Machine Learning project that predicts the rating of an Indian movie based on features such as release year, duration, genre, director, and actors.

The project uses historical IMDb movie data to analyze movie characteristics and build regression models that estimate movie ratings.

The main objective is to explore data analysis, preprocessing, feature engineering, and machine learning techniques.

## 🎯 Objectives

- Analyze historical Indian movie data.
- Perform exploratory data analysis (EDA).
- Clean and preprocess the dataset.
- Extract useful features for machine learning.
- Train and compare multiple regression models.
- Predict movie ratings using the trained model.

## 📂 Dataset

**Dataset:** IMDb Movies India

**Source:** [Kaggle – IMDb India Movies](https://www.kaggle.com/datasets/adrianmcmahon/imdb-india-movies)

The original dataset contains 15,509 records and 10 columns.

Important features include:

- Name
- Year
- Duration
- Genre
- Rating
- Votes
- Director
- Actor 1
- Actor 2
- Actor 3

After removing duplicate records and movies without ratings, 7,919 records were retained for model training.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Google Colab
- Jupyter Notebook

## ⚙️ Project Workflow

### 1. Data Collection
Collected the IMDb Movies India dataset from Kaggle.

### 2. Exploratory Data Analysis
Analyzed movie ratings, genres, directors, release years, and votes.

Generated visualizations:
- Rating Distribution
- Movies Per Year
- Top Genres
- Top Directors
- Votes vs Rating

### 3. Data Preprocessing
- Removed duplicate records.
- Removed records without target ratings.
- Handled missing values.
- Converted numerical features.
- Combined genre, director, and actor information into text features.

### 4. Feature Engineering
Selected the following features:

- Year
- Duration
- Genre
- Director
- Actors

Used TF-IDF vectorization to convert movie-related text into numerical features.

### 5. Model Training

Four regression algorithms were trained and evaluated:

- Ridge Regression
- Decision Tree Regressor
- Random Forest Regressor
- Extra Trees Regressor

## 📊 Model Evaluation Results

The models were evaluated using MAE, RMSE, and R² Score.

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Extra Trees | 0.8935 | 1.1520 | 0.2862 |
| Random Forest | 0.9043 | 1.1636 | 0.2717 |
| Ridge Regression | 0.9245 | 1.1749 | 0.2575 |
| Decision Tree | 1.0649 | 1.3908 | -0.0404 |

**Best Performing Model: Extra Trees Regressor**

- MAE: 0.8935
- RMSE: 1.1520
- R² Score: 0.2862

The Extra Trees Regressor achieved the best performance among the four tested models.

## 🎥 Sample Prediction

**Sample Movie Features:**
- Year: 2024
- Duration: 120 minutes
- Genre: Action Thriller
- Director: S. S. Rajamouli
- Lead Actor: Prabhas

**Predicted Movie Rating: 5.86 / 10**

This is an illustrative model prediction, not an actual IMDb rating.

## 📁 Project Structure

```text
Movie_Rating_Prediction/
│
├── outputs/
│   ├── cleaned_movies.csv
│   ├── model_results.csv
│   ├── movies_per_year.png
│   ├── rating_distribution.png
│   ├── top_directors.png
│   ├── top_genres.png
│   └── votes_vs_rating.png
│
├── saved_model/
│   └── movie_rating_model.pkl
│
├── IMDb Movies India.csv
├── eda.py
├── train.py
├── preprocessing.py
├── model_training.py
├── predict.py
├── requirements.txt
└── README.md
```

## 🚀 Installation and Usage

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the project folder

```bash
cd Movie_Rating_Prediction
```

### Step 3: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run exploratory data analysis

```bash
python eda.py
```

### Step 5: Run preprocessing

```bash
python preprocessing.py
```

### Step 6: Train the model

```bash
python model_training.py
```

### Step 7: Predict movie ratings

```bash
python show_predictions.py
```

**Note:** The trained model is saved in `saved_model/movie_rating_model.pkl`. The prediction script requires the saved model and compatible Scikit-learn dependencies. Google Colab was used for model training and prediction testing during development.

## 📈 Future Improvements

- Improve model accuracy through hyperparameter tuning.
- Experiment with additional machine learning algorithms.
- Include more movie-related features.
- Develop a web-based prediction interface.
- Improve generalization on unseen movies.

## 👨‍💻 Author

**Anirban Bagchi**

Computer Science Engineering (AI & ML) Student

## 📜 License

This project is developed for educational and learning purposes.
