# House Price Prediction — End-to-End ML Pipeline
## 🚀 Live Demo

**Try the application:** [House Price Prediction App]https://housepriceprediction-ltzxhkvcrnkhtwdxqjmh4x.streamlit.app/
An intermediate-level machine learning project demonstrating a complete regression workflow, from exploratory data analysis and preprocessing to model comparison, hyperparameter tuning, evaluation, and model explainability using SHAP.

**Maintained by:** [Debaraj Patra](https://github.com/Debaraj-Patra)

## Project Overview

This repository contains a house price prediction project built around a reusable Scikit-learn machine learning pipeline.

The project demonstrates an end-to-end workflow using a synthetically generated housing dataset containing 1,500 properties and 14 features.

The workflow covers:

- Exploratory Data Analysis (EDA)
- Data cleaning and preprocessing
- Model training and comparison
- Hyperparameter optimization
- Model evaluation
- Model explainability using SHAP
- Saving and loading trained models using Joblib

Unlike a notebook containing isolated operations, the project uses Scikit-learn's `Pipeline` and `ColumnTransformer` to combine preprocessing and model training into a reusable workflow.

The dataset is synthetically generated using realistic real-estate relationships, including property area, quality scores, neighborhood premiums, and property age. Missing values and outliers are also introduced to simulate practical data-cleaning challenges.

## Project Attribution

This repository is maintained by [Debaraj Patra](https://github.com/Debaraj-Patra).

## Features

| Stage | Description |
|---|---|
| EDA | Distribution plots, correlation heatmaps, neighborhood comparisons and scatter plots |
| Data Cleaning | Missing-value imputation and handling of outliers |
| Preprocessing | Numeric scaling and categorical one-hot encoding |
| Modeling | Linear Regression, Ridge, Random Forest and Gradient Boosting |
| Hyperparameter Tuning | GridSearchCV with 5-fold cross-validation |
| Evaluation | RMSE, MAE, R², actual-vs-predicted plots and residual analysis |
| Explainability | SHAP summary plots and feature importance |
| Model Persistence | Saving and loading the complete pipeline using Joblib |

## Tech Stack

- **Language:** Python 3.10
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Explainable AI:** SHAP
- **Model Persistence:** Joblib
- **Development Environment:** Jupyter Notebook

## Project Structure

```text
house-price-prediction/
│
├── data/
│   └── housing.csv
│
├── notebooks/
│   └── House_Price_Prediction.ipynb
│
├── src/
│   ├── generate_data.py
│   ├── train_pipeline.py
│   ├── predict.py
│   └── build_notebook.py
│
├── models/
│   ├── house_price_pipeline.pkl
│   └── sample_input.csv
│
├── outputs/
│   ├── 01_price_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_price_by_neighborhood.png
│   ├── 04_area_vs_price.png
│   ├── 05_model_comparison.png
│   ├── 06_actual_vs_predicted.png
│   ├── 07_residuals.png
│   ├── 08_shap_summary.png
│   ├── model_comparison.csv
│   └── shap_feature_importance.csv
│
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Debaraj-Patra/house-price-prediction-study.git

cd house-price-prediction-study
```

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate the dataset

```bash
python src/generate_data.py
```

This generates the synthetic housing dataset containing 1,500 records.

### 5. Run the training pipeline

```bash
python src/train_pipeline.py
```

The training script performs the following operations:

- Exploratory Data Analysis
- Data preprocessing
- Training and comparison of four regression models
- Hyperparameter tuning using GridSearchCV
- Evaluation on the test dataset
- SHAP-based feature explainability
- Saving the trained machine learning pipeline

### 6. Generate predictions

```bash
python src/predict.py
```

The prediction script loads the saved model and predicts house prices for new input data.

### 7. Explore the Jupyter Notebook

```bash
jupyter notebook notebooks/House_Price_Prediction.ipynb
```

The notebook provides a step-by-step walkthrough of the machine learning workflow.

## Results Summary

The original project documentation reports the following results:

| Metric | Reported Result |
|---|---|
| Dataset Size | 1,500 houses |
| Number of Features | 14 |
| Best Model | Tuned Gradient Boosting |
| Number of CV Folds | 5 |
| Test R² | 0.872 |
| Test RMSE | Approximately $31,850 |
| Test MAE | Approximately $24,281 |

These are results reported by the original project documentation. They should be independently reproduced before being presented as verified results from this repository.

### Important Features Identified by SHAP

The original analysis identifies the following important features:

1. `area_sqft` — Property square footage
2. `house_style_Single_Family` — Property style
3. `neighborhood_Downtown` — Neighborhood/location premium
4. `overall_qual` — Overall quality score
5. Neighborhood-related categorical features

## Understanding the Machine Learning Workflow

The project demonstrates several important machine learning concepts.

**1. Synthetic Data Generation**

The dataset generator creates housing records using relationships between area, quality, location, property age, and amenities. It also introduces missing values and outliers.

**2. Exploratory Data Analysis**

Visualizations help identify feature distributions, correlations, neighborhood price differences, and relationships between property area and price.

**3. Train-Test Split**

The dataset is divided into training and testing sets before fitting preprocessing transformations. This helps prevent data leakage.

**4. Preprocessing Pipeline**

A `ColumnTransformer` handles numerical and categorical features separately:

- Numerical features: median imputation and scaling.
- Categorical features: most-frequent imputation and one-hot encoding.

**5. Model Comparison**

Four regression algorithms are evaluated using the same preprocessing workflow.

**6. Hyperparameter Optimization**

GridSearchCV uses five-fold cross-validation to identify a suitable Gradient Boosting configuration.

**7. Model Evaluation**

The project uses:

- RMSE to penalize larger prediction errors.
- MAE to measure average absolute prediction error.
- R² to measure the proportion of target variance explained by the model.

**8. Model Explainability**

SHAP helps explain how individual features contribute to model predictions.

**9. Model Persistence**

Joblib saves the preprocessing and prediction pipeline together, allowing the same transformations to be applied during inference.

## Key Learning Outcomes

- Understanding end-to-end machine learning project organization.
- Building reusable Scikit-learn pipelines.
- Working with numerical and categorical data.
- Preventing data leakage during preprocessing.
- Comparing regression algorithms.
- Performing hyperparameter optimization.
- Evaluating regression models using multiple metrics.
- Understanding feature importance and SHAP explanations.
- Saving and loading trained machine learning pipelines.

## Future Improvements

- [ ] Experiment with XGBoost and LightGBM.
- [ ] Add feature engineering.
- [ ] Explore RandomizedSearchCV and Optuna.
- [ ] Experiment with geographic features.
- [ ] Develop an interactive Streamlit prediction application.
- [ ] Add unit tests for preprocessing and prediction.
- [ ] Experiment with target transformations.


**Repository Maintainer:** [Debaraj Patra](https://github.com/Debaraj-Patra)

**Project Category:** Machine Learning | Regression | End-to-End Data Science

**Project Level:** Intermediate
