# House Price Prediction - Model Evaluation Report

## Project Overview

This project builds a beginner-friendly machine learning model to predict house prices using area, bedrooms, location, and house age. The goal is to practice the full supervised learning workflow: data loading, exploration, preparation, model training, evaluation, improvement, and interpretation.

## Dataset

- File: `house_data.csv`
- Rows: 300
- Columns: 5
- Target variable: `price`
- Features: `area_sqft`, `bedrooms`, `location`, `house_age`

The dataset has no missing values. Location is categorical and is converted with one-hot encoding before modeling.

## Methodology

1. Loaded the dataset and reviewed column types, missing values, descriptive statistics, and feature relationships.
2. Prepared features by encoding the categorical `location` column.
3. Split the data into 80% training and 20% testing using a fixed random seed.
4. Implemented linear regression from scratch using the normal equation.
5. Trained a scikit-learn `LinearRegression` model.
6. Evaluated predictions using MAE, MSE, RMSE, and R2.
7. Compared linear regression with polynomial regression, decision tree, and random forest models.
8. Interpreted coefficients and feature importance to identify the strongest drivers of price.

## Final Linear Regression Performance

HOUSE PRICE PREDICTION MODEL

- MAE: $30,064
- MSE: $1,558,131,129
- RMSE: $39,473
- R2 Score: 0.91
- Best Features: Area, Location, House Age

## Results Interpretation

The model explains about 91% of the variation in house prices on the test set. Area is the strongest positive driver because larger houses generally cost more. Urban and suburban locations also increase predicted price compared with rural homes. House age has a negative relationship with price, meaning older houses tend to be valued lower when other features are similar.

The MAE means the model's average prediction error is about $30,064. For a simple dataset and beginner model, this is a solid result, but it can still improve by adding more real-world features such as bathrooms, lot size, school rating, distance to city center, renovation quality, and market date.

## Visual Documentation

The file `predictions_vs_actual.png` shows predicted values against actual house prices. Points closer to the red diagonal line are more accurate predictions.

## Testing Evidence

- Train-test split used with `test_size=0.20`
- Metrics calculated only on test data
- 5-fold cross-validation included in the notebook
- Multiple models compared for validation

## Quality Standards Checklist

- [x] Clear project overview
- [x] Setup instructions in README
- [x] Well-organized code and file hierarchy
- [x] Visual documentation with prediction chart
- [x] Technical explanation of algorithms and evaluation
- [x] Testing evidence and validation metrics
- [x] At least 3 evaluation metrics
- [x] scikit-learn implementation
- [x] Linear regression from scratch
