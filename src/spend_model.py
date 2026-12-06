
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# Read the clean subscriber data
project_folder = Path(__file__).resolve().parent.parent

subscribers = pd.read_csv(
    project_folder / "data" / "clean" / "subscribers.csv"
)

print("Total subscribers:", len(subscribers))
print("Data shape:", subscribers.shape)


# Select subscribers who did not churn
stayed_subscribers = subscribers[
    subscribers["churned"] == 0
].copy()

print("Subscribers who stayed:", len(stayed_subscribers))
print(
    "Missing target values:",
    stayed_subscribers["next_cycle_recharge_inr"].isna().sum()
)


# Select the seven input features and target
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = stayed_subscribers[features]
y = stayed_subscribers["next_cycle_recharge_inr"]

print("Input data shape:", X.shape)
print("Target data shape:", y.shape)


# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# Create the Linear Regression pipeline
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

linear_predictions = linear_pipeline.predict(X_test)

linear_r2 = r2_score(y_test, linear_predictions)
linear_mae = mean_absolute_error(y_test, linear_predictions)
linear_rmse = np.sqrt(mean_squared_error(y_test, linear_predictions))

linear_cv_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

linear_cv_r2 = linear_cv_scores.mean()

print("\nLinear Regression Results:")
print("Cross-Validation R2:", round(linear_cv_r2, 4))
print("R2 Score:", round(linear_r2, 4))
print("MAE:", round(linear_mae, 2))
print("RMSE:", round(linear_rmse, 2))


# Create the Ridge Regression pipeline
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

ridge_grid = GridSearchCV(
    ridge_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

ridge_grid.fit(X_train, y_train)

best_ridge_model = ridge_grid.best_estimator_

ridge_predictions = best_ridge_model.predict(X_test)

ridge_r2 = r2_score(y_test, ridge_predictions)
ridge_mae = mean_absolute_error(y_test, ridge_predictions)
ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_predictions))

print("\nRidge Regression Results:")
print("Best Alpha:", ridge_grid.best_params_["model__alpha"])
print("Cross-Validation R2:", round(ridge_grid.best_score_, 4))
print("R2 Score:", round(ridge_r2, 4))
print("MAE:", round(ridge_mae, 2))
print("RMSE:", round(ridge_rmse, 2))


# Create the Lasso Regression pipeline
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    lasso_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

lasso_grid.fit(X_train, y_train)

best_lasso_model = lasso_grid.best_estimator_

lasso_predictions = best_lasso_model.predict(X_test)

lasso_r2 = r2_score(y_test, lasso_predictions)
lasso_mae = mean_absolute_error(y_test, lasso_predictions)
lasso_rmse = np.sqrt(mean_squared_error(y_test, lasso_predictions))

print("\nLasso Regression Results:")
print("Best Alpha:", lasso_grid.best_params_["model__alpha"])
print("Cross-Validation R2:", round(lasso_grid.best_score_, 4))
print("R2 Score:", round(lasso_r2, 4))
print("MAE:", round(lasso_mae, 2))
print("RMSE:", round(lasso_rmse, 2))


# Display Lasso coefficients
lasso_coefficients = best_lasso_model.named_steps["model"].coef_

print("\nLasso Coefficients:")

for feature, coefficient in zip(features, lasso_coefficients):
    print(feature, ":", coefficient)

zero_features = [
    feature
    for feature, coefficient in zip(features, lasso_coefficients)
    if coefficient == 0
]

print("\nFeatures with zero coefficients:")
print(zero_features)


# Coefficient stability using five 80% training samples
linear_coefficients = []
ridge_coefficients = []

for k in range(5):

    X_sample = X_train.sample(frac=0.8, random_state=k)
    y_sample = y_train.loc[X_sample.index]

    # Linear Regression
    linear_sample_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_sample_pipeline.fit(X_sample, y_sample)

    linear_coefficient = (
        linear_sample_pipeline.named_steps["model"].coef_[
            features.index("hours_watched_per_week")
        ]
    )

    linear_coefficients.append(linear_coefficient)

    # Ridge Regression with alpha=30
    ridge_sample_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_sample_pipeline.fit(X_sample, y_sample)

    ridge_coefficient = (
        ridge_sample_pipeline.named_steps["model"].coef_[
            features.index("hours_watched_per_week")
        ]
    )

    ridge_coefficients.append(ridge_coefficient)


# Calculate population standard deviation of coefficients
linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nCoefficient Stability Results:")
print("Linear Regression coefficients:", linear_coefficients)
print("Ridge Regression coefficients:", ridge_coefficients)
print(
    "Linear Regression coefficient standard deviation:",
    round(linear_std, 4)
)
print(
    "Ridge Regression coefficient standard deviation:",
    round(ridge_std, 4)
)

# Revenue at Risk for Part B test subscribers

# Read Part B test scores
test_scores = pd.read_csv(
    project_folder / "outputs" / "test_scores.csv"
)

# Read subscriber segment assignments
segments = pd.read_csv(
    project_folder / "outputs" / "segments.csv"
)

# Get the seven input features for all test subscribers
test_subscribers = test_scores.merge(
    subscribers[["subscriber_id"] + features],
    on="subscriber_id",
    how="left"
)

# Predict next-cycle recharge using the best Ridge model
test_subscribers["predicted_next_recharge_inr"] = (
    best_ridge_model.predict(test_subscribers[features])
)

# Calculate revenue at risk
test_subscribers["revenue_at_risk_inr"] = (
    test_subscribers["churn_probability"]
    * test_subscribers["predicted_next_recharge_inr"]
)

# Add segment names
test_subscribers = test_subscribers.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

# Select the top 15 subscribers by revenue at risk
retention_priority = test_subscribers.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# Select the required output columns
retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save the retention priority list
retention_priority.to_csv(
    project_folder / "outputs" / "retention_priority.csv",
    index=False
)

# Display the results
print("\nRevenue at Risk Results:")
print("Subscribers in priority list:", len(retention_priority))
print(
    "Total revenue at risk:",
    round(retention_priority["revenue_at_risk_inr"].sum(), 2)
)
print(
    "Number of actually churned subscribers:",
    int(retention_priority["churned"].sum())
)

print("\nRetention Priority List:")
print(retention_priority.to_string(index=False))