# Social_Media_Advertisement_Classification

A machine learning classification project that predicts whether a user will purchase a product advertised on social media based on demographic and salary features (`Age` and `EstimatedSalary`).

## Project Overview
This project walks through an end-to-end supervised learning workflow:
1. **Exploratory Data Analysis (EDA):** Inspected dataset schema, summary statistics, and class distributions using Pandas and Seaborn.
2. **Data Preprocessing:** Encoded categorical variables and split the dataset into 80% training (320 rows) and 20% testing (80 rows) sets.
3. **Model Benchmarking:** Trained and evaluated multiple classification algorithms from Scikit-learn.
4. **Hyperparameter Tuning:** Applied 5-fold `GridSearchCV` and `RandomizedSearchCV` to optimize a `RandomForestClassifier`.
5. **Evaluation:** Assessed performance using accuracy, precision, recall, F1-score, and confusion matrices.

## Dataset
- **File:** `Social_Network_Ads.csv`
- **Rows:** 400 user records (0 missing values)
- **Columns:**
  - `User ID` (Identifier)
  - `Gender` (Encoded: `Male` = 1, `Female` = 0)
  - `Age` (Numeric: 18–60 years)
  - `EstimatedSalary` (Numeric: 15,000–150,000)
  - `Purchased` (Target variable: `0` = Not Purchased, `1` = Purchased)
- **Features Used for Modeling:** `Age`, `EstimatedSalary`

## Model Comparison (Test Set — 80 Samples)

| Model | Accuracy | Purchaser (Class 1) Precision | Purchaser (Class 1) Recall | Purchaser (Class 1) F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 82.5% | 0.72 | 0.59 | 0.65 |
| Decision Tree (Default) | 90.0% | 0.79 | 0.86 | 0.83 |
| Decision Tree (`max_depth=5`) | 89.0% | 0.76 | 0.86 | 0.81 |
| Gaussian Naive Bayes | 86.0% | 0.76 | 0.73 | 0.74 |
| Multinomial Naive Bayes | 72.0% | 0.50 | 0.23 | 0.31 |
| Support Vector Machine (SVC) | 78.0% | 0.67 | 0.36 | 0.47 |
| **Random Forest (GridSearchCV)** | **90.0%** | **0.77** | **0.91** | **0.83** |
| **Random Forest (RandomizedSearchCV)** | **90.0%** | **0.77** | **0.91** | **0.83** |

## Hyperparameter Tuning Results (Random Forest, 5-Fold CV)
- **GridSearchCV (405 fits):**
  - Best Parameters: `{'max_depth': 10, 'min_samples_leaf': 2, 'min_samples_split': 2, 'n_estimators': 300}`
  - Best CV Score: **91.25%** | Test Accuracy: **90.0%**
- **RandomizedSearchCV (250 fits):**
  - Best Parameters: `{'n_estimators': 100, 'min_samples_split': 10, 'min_samples_leaf': 9, 'max_depth': 5}`
  - Best CV Score: **91.56%** | Test Accuracy: **90.0%**

## Tech Stack
- **Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn

## How to Run Locally
```bash
git clone [https://github.com/shadmaniahrar/Social_Media_Advertisement_Classification.git](https://github.com/shadmaniahrar/Social_Media_Advertisement_Classification.git)
cd Social_Media_Advertisement_Classification
pip install numpy pandas matplotlib seaborn scikit-learn
# Open and run the Jupyter Notebook in VS Code or Jupyter
