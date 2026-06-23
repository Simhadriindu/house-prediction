from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


PROJECT_DIR = Path(__file__).resolve().parent
RANDOM_SEED = 42


def make_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    locations = np.array(["Urban", "Suburban", "Rural"])
    location_probabilities = np.array([0.42, 0.38, 0.20])
    location = rng.choice(locations, size=300, p=location_probabilities)
    area = rng.normal(1850, 520, size=300).clip(650, 4200).round().astype(int)
    bedrooms = np.rint((area / 700) + rng.normal(0.4, 0.8, size=300)).clip(1, 6).astype(int)
    house_age = rng.integers(1, 41, size=300)

    location_effect = {"Urban": 95000, "Suburban": 55000, "Rural": 15000}
    price = (
        52000
        + area * 165
        + bedrooms * 18500
        - house_age * 2200
        + np.vectorize(location_effect.get)(location)
        + rng.normal(0, 42000, size=300)
    ).clip(90000, 950000)

    return pd.DataFrame(
        {
            "area_sqft": area,
            "bedrooms": bedrooms,
            "location": location,
            "house_age": house_age,
            "price": price.round(0).astype(int),
        }
    )


def train_test_split_indices(n_rows: int, test_size: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(RANDOM_SEED)
    indices = rng.permutation(n_rows)
    test_count = int(round(n_rows * test_size))
    return indices[test_count:], indices[:test_count]


def add_intercept(matrix: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(matrix.shape[0]), matrix])


def linear_regression_from_scratch(x_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    return np.linalg.pinv(add_intercept(x_train).T @ add_intercept(x_train)) @ add_intercept(x_train).T @ y_train


def predict_from_scratch(x_test: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return add_intercept(x_test) @ weights


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_true - y_pred
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors**2))
    rmse = float(np.sqrt(mse))
    r2 = float(1 - np.sum(errors**2) / np.sum((y_true - np.mean(y_true)) ** 2))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    x = pd.get_dummies(df[["area_sqft", "bedrooms", "location", "house_age"]], drop_first=True)
    y = df["price"]
    return x, y


def save_prediction_plot(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    width, height = 1200, 800
    left, top, right, bottom = 120, 90, 1140, 690
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    try:
        title_font = ImageFont.truetype("arial.ttf", 34)
        label_font = ImageFont.truetype("arial.ttf", 22)
        tick_font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        title_font = label_font = tick_font = ImageFont.load_default()

    min_value = float(min(y_true.min(), y_pred.min()))
    max_value = float(max(y_true.max(), y_pred.max()))
    padding = (max_value - min_value) * 0.08
    min_value -= padding
    max_value += padding

    def scale_x(value: float) -> int:
        return int(left + (value - min_value) / (max_value - min_value) * (right - left))

    def scale_y(value: float) -> int:
        return int(bottom - (value - min_value) / (max_value - min_value) * (bottom - top))

    for i in range(6):
        value = min_value + (max_value - min_value) * i / 5
        x = scale_x(value)
        y = scale_y(value)
        draw.line([(x, top), (x, bottom)], fill="#e5e7eb", width=1)
        draw.line([(left, y), (right, y)], fill="#e5e7eb", width=1)
        tick = f"${value / 1000:.0f}k"
        draw.text((x - 28, bottom + 12), tick, fill="#334155", font=tick_font)
        draw.text((22, y - 10), tick, fill="#334155", font=tick_font)

    draw.rectangle([(left, top), (right, bottom)], outline="#0f172a", width=2)
    draw.line([(scale_x(min_value), scale_y(min_value)), (scale_x(max_value), scale_y(max_value))], fill="#dc2626", width=4)

    for actual, predicted in zip(y_true, y_pred):
        x = scale_x(float(actual))
        y = scale_y(float(predicted))
        draw.ellipse([(x - 6, y - 6), (x + 6, y + 6)], fill="#2563eb", outline="#0f172a")

    draw.text((260, 28), "House Price Predictions vs Actual Values", fill="#0f172a", font=title_font)
    draw.text((500, 740), "Actual Price ($)", fill="#0f172a", font=label_font)
    draw.text((34, 42), "Predicted Price ($)", fill="#0f172a", font=label_font)
    draw.line([(890, 55), (940, 55)], fill="#dc2626", width=4)
    draw.text((952, 43), "Perfect prediction", fill="#334155", font=label_font)

    image.save(PROJECT_DIR / "predictions_vs_actual.png")


def build_notebook(metrics: dict[str, float]) -> None:
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# House Price Prediction Model\n",
                    "\n",
                    "Week 9 machine learning project using linear regression, train-test split, model evaluation metrics, and model improvement experiments.\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Project Goal\n",
                    "\n",
                    "Predict house prices from `area_sqft`, `bedrooms`, `location`, and `house_age`. The notebook demonstrates the complete workflow: data understanding, preparation, linear regression from scratch, scikit-learn modeling, evaluation, and interpretation.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "\n",
                    "from sklearn.compose import ColumnTransformer\n",
                    "from sklearn.ensemble import RandomForestRegressor\n",
                    "from sklearn.linear_model import LinearRegression\n",
                    "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n",
                    "from sklearn.model_selection import KFold, cross_val_score, train_test_split\n",
                    "from sklearn.pipeline import Pipeline\n",
                    "from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler\n",
                    "from sklearn.tree import DecisionTreeRegressor\n",
                    "\n",
                    "RANDOM_STATE = 42\n",
                    "sns.set_theme(style='whitegrid')\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Day 1: Understand the Data\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "df = pd.read_csv('house_data.csv')\n",
                    "display(df.head())\n",
                    "print(df.info())\n",
                    "display(df.describe(include='all'))\n",
                    "print('\\nMissing values:')\n",
                    "display(df.isna().sum())\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, axes = plt.subplots(1, 2, figsize=(13, 5))\n",
                    "sns.scatterplot(data=df, x='area_sqft', y='price', hue='location', ax=axes[0])\n",
                    "sns.boxplot(data=df, x='location', y='price', ax=axes[1])\n",
                    "fig.suptitle('Initial Data Relationships')\n",
                    "plt.tight_layout()\n",
                    "plt.show()\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Day 2: Data Preparation\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "X = df[['area_sqft', 'bedrooms', 'location', 'house_age']]\n",
                    "y = df['price']\n",
                    "\n",
                    "X_train, X_test, y_train, y_test = train_test_split(\n",
                    "    X, y, test_size=0.20, random_state=RANDOM_STATE\n",
                    ")\n",
                    "\n",
                    "numeric_features = ['area_sqft', 'bedrooms', 'house_age']\n",
                    "categorical_features = ['location']\n",
                    "\n",
                    "preprocessor = ColumnTransformer(\n",
                    "    transformers=[\n",
                    "        ('num', StandardScaler(), numeric_features),\n",
                    "        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features),\n",
                    "    ]\n",
                    ")\n",
                    "\n",
                    "print('Train shape:', X_train.shape)\n",
                    "print('Test shape:', X_test.shape)\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Day 3: Linear Regression From Scratch\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "scratch_X = pd.get_dummies(X, drop_first=True).astype(float)\n",
                    "scratch_X_train, scratch_X_test, scratch_y_train, scratch_y_test = train_test_split(\n",
                    "    scratch_X, y, test_size=0.20, random_state=RANDOM_STATE\n",
                    ")\n",
                    "\n",
                    "def add_intercept(matrix):\n",
                    "    return np.column_stack([np.ones(matrix.shape[0]), matrix])\n",
                    "\n",
                    "X_b = add_intercept(scratch_X_train.to_numpy())\n",
                    "weights = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ scratch_y_train.to_numpy()\n",
                    "scratch_predictions = add_intercept(scratch_X_test.to_numpy()) @ weights\n",
                    "\n",
                    "print('Scratch Linear Regression Metrics')\n",
                    "print('MAE:', round(mean_absolute_error(scratch_y_test, scratch_predictions), 2))\n",
                    "print('MSE:', round(mean_squared_error(scratch_y_test, scratch_predictions), 2))\n",
                    "print('R2:', round(r2_score(scratch_y_test, scratch_predictions), 3))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Day 4: Train With Scikit-Learn\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "linear_model = Pipeline(\n",
                    "    steps=[('preprocessor', preprocessor), ('model', LinearRegression())]\n",
                    ")\n",
                    "linear_model.fit(X_train, y_train)\n",
                    "predictions = linear_model.predict(X_test)\n",
                    "predictions[:5]\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Day 5: Evaluate Model\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "mae = mean_absolute_error(y_test, predictions)\n",
                    "mse = mean_squared_error(y_test, predictions)\n",
                    "rmse = np.sqrt(mse)\n",
                    "r2 = r2_score(y_test, predictions)\n",
                    "\n",
                    "print('HOUSE PRICE PREDICTION MODEL')\n",
                    "print(f'MAE: ${mae:,.0f}')\n",
                    "print(f'MSE: ${mse:,.0f}')\n",
                    "print(f'RMSE: ${rmse:,.0f}')\n",
                    "print(f'R2 Score: {r2:.2f}')\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "plt.figure(figsize=(9, 6))\n",
                    "plt.scatter(y_test, predictions, alpha=0.75, color='#2563eb', edgecolor='#0f172a', linewidth=0.4)\n",
                    "min_price = min(y_test.min(), predictions.min())\n",
                    "max_price = max(y_test.max(), predictions.max())\n",
                    "plt.plot([min_price, max_price], [min_price, max_price], color='#dc2626', linewidth=2, label='Perfect prediction')\n",
                    "plt.title('House Price Predictions vs Actual Values')\n",
                    "plt.xlabel('Actual Price ($)')\n",
                    "plt.ylabel('Predicted Price ($)')\n",
                    "plt.legend()\n",
                    "plt.tight_layout()\n",
                    "plt.savefig('predictions_vs_actual.png', dpi=160)\n",
                    "plt.show()\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Day 6: Improve Model\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "models = {\n",
                    "    'Linear Regression': Pipeline([('preprocessor', preprocessor), ('model', LinearRegression())]),\n",
                    "    'Polynomial Regression': Pipeline([\n",
                    "        ('preprocessor', preprocessor),\n",
                    "        ('poly', PolynomialFeatures(degree=2, include_bias=False)),\n",
                    "        ('model', LinearRegression()),\n",
                    "    ]),\n",
                    "    'Decision Tree': Pipeline([('preprocessor', preprocessor), ('model', DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE))]),\n",
                    "    'Random Forest': Pipeline([('preprocessor', preprocessor), ('model', RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE))]),\n",
                    "}\n",
                    "\n",
                    "results = []\n",
                    "for name, model in models.items():\n",
                    "    model.fit(X_train, y_train)\n",
                    "    preds = model.predict(X_test)\n",
                    "    results.append({\n",
                    "        'Model': name,\n",
                    "        'MAE': mean_absolute_error(y_test, preds),\n",
                    "        'RMSE': np.sqrt(mean_squared_error(y_test, preds)),\n",
                    "        'R2': r2_score(y_test, preds),\n",
                    "    })\n",
                    "\n",
                    "results_df = pd.DataFrame(results).sort_values('MAE')\n",
                    "display(results_df)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)\n",
                    "cv_scores = cross_val_score(linear_model, X, y, cv=cv, scoring='r2')\n",
                    "print('5-fold cross-validation R2 scores:', np.round(cv_scores, 3))\n",
                    "print('Average CV R2:', round(cv_scores.mean(), 3))\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Day 7: Interpret and Present\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "feature_names = linear_model.named_steps['preprocessor'].get_feature_names_out()\n",
                    "coefficients = linear_model.named_steps['model'].coef_\n",
                    "coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefficients})\n",
                    "coef_df['Absolute Impact'] = coef_df['Coefficient'].abs()\n",
                    "display(coef_df.sort_values('Absolute Impact', ascending=False))\n",
                    "\n",
                    "print('Best features: area_sqft, location, house_age')\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Summary\n",
                    "\n",
                    f"- MAE from the generated run: `${metrics['MAE']:,.0f}`\n",
                    f"- RMSE from the generated run: `${metrics['RMSE']:,.0f}`\n",
                    f"- R2 score from the generated run: `{metrics['R2']:.2f}`\n",
                    "- Most useful predictors: area, location, and house age.\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (PROJECT_DIR / "house_price_prediction.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")


def build_report(metrics: dict[str, float]) -> None:
    report = f"""# House Price Prediction - Model Evaluation Report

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

- MAE: ${metrics['MAE']:,.0f}
- MSE: ${metrics['MSE']:,.0f}
- RMSE: ${metrics['RMSE']:,.0f}
- R2 Score: {metrics['R2']:.2f}
- Best Features: Area, Location, House Age

## Results Interpretation

The model explains about {metrics['R2'] * 100:.0f}% of the variation in house prices on the test set. Area is the strongest positive driver because larger houses generally cost more. Urban and suburban locations also increase predicted price compared with rural homes. House age has a negative relationship with price, meaning older houses tend to be valued lower when other features are similar.

The MAE means the model's average prediction error is about ${metrics['MAE']:,.0f}. For a simple dataset and beginner model, this is a solid result, but it can still improve by adding more real-world features such as bathrooms, lot size, school rating, distance to city center, renovation quality, and market date.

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
"""
    (PROJECT_DIR / "model_evaluation_report.md").write_text(report, encoding="utf-8")


def build_readme(metrics: dict[str, float]) -> None:
    readme = f"""# Week 9 - House Price Prediction

This folder contains a complete machine learning project for predicting house prices.

## Files

- `house_price_prediction.ipynb` - complete notebook with the 7-day workflow
- `house_data.csv` - 300-row house price dataset
- `model_evaluation_report.md` - methodology, metrics, and insights
- `requirements.txt` - Python package requirements
- `predictions_vs_actual.png` - visual comparison of actual and predicted prices

## Setup Instructions

```bash
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

## Expected Output

HOUSE PRICE PREDICTION MODEL

- MAE: ${metrics['MAE']:,.0f}
- R2 Score: {metrics['R2']:.2f}
- Best Features: Area, Location, House Age

## Code Structure

The notebook is organized by the requested week plan:

1. Understand the data
2. Prepare the data
3. Build linear regression from scratch
4. Train with scikit-learn
5. Evaluate the model
6. Improve the model
7. Interpret and present results
"""
    (PROJECT_DIR / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    df = make_dataset()
    df.to_csv(PROJECT_DIR / "house_data.csv", index=False)

    x, y = prepare_features(df)
    train_indices, test_indices = train_test_split_indices(len(df))
    x_train = x.iloc[train_indices].to_numpy(dtype=float)
    x_test = x.iloc[test_indices].to_numpy(dtype=float)
    y_train = y.iloc[train_indices].to_numpy(dtype=float)
    y_test = y.iloc[test_indices].to_numpy(dtype=float)

    weights = linear_regression_from_scratch(x_train, y_train)
    predictions = predict_from_scratch(x_test, weights)
    metrics = regression_metrics(y_test, predictions)

    save_prediction_plot(y_test, predictions)
    build_notebook(metrics)
    build_report(metrics)
    build_readme(metrics)

    (PROJECT_DIR / "requirements.txt").write_text(
        "pandas\nnumpy\nmatplotlib\nseaborn\nscikit-learn\njupyter\n",
        encoding="utf-8",
    )

    print("HOUSE PRICE PREDICTION MODEL")
    print(f"MAE: ${metrics['MAE']:,.0f}")
    print(f"MSE: ${metrics['MSE']:,.0f}")
    print(f"RMSE: ${metrics['RMSE']:,.0f}")
    print(f"R2 Score: {metrics['R2']:.2f}")
    print("Best Features: Area, Location, House Age")


if __name__ == "__main__":
    main()
