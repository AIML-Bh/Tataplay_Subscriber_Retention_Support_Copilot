import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV
import joblib


subscribers = pd.read_csv("data/clean/subscribers.csv")    #Get the cleaned datasets 
recharges = pd.read_csv("data/clean/recharges.csv")

print("Subscribers shape: ",subscribers.shape)

# Convert recharge_date into datetime format
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

report_date = pd.to_datetime("2026-03-31")


# Keep records up to 31 March 2026
recharges = recharges[recharges["recharge_date"] <= report_date]

# Count successful recharges
n_success_6m = recharges[recharges["status"] == "success"].groupby("subscriber_id").size()

# Count failed recharges
n_failed_6m = recharges[recharges["status"] == "failed"].groupby("subscriber_id").size()

recency_days = ( report_date - recharges[recharges["status"] == "success"].groupby("subscriber_id")["recharge_date"].max()).dt.days

#join computed recharge features to the subscriber dataset
subscribers["n_success_6m"] = subscribers["subscriber_id"].map(n_success_6m).fillna(0)
subscribers["n_failed_6m"] = subscribers["subscriber_id"].map(n_failed_6m).fillna(0)
subscribers["recency_days"] = subscribers["subscriber_id"].map(recency_days)

# Check the missing recency values
print("Missing recency_days:", subscribers["recency_days"].isna().sum())

print("After joining the computed features, the shape is: ",subscribers.shape)

# Check subscribers who have no recharge records
subscribers_without_recharge = subscribers[~subscribers["subscriber_id"].isin(recharges["subscriber_id"])]

print("Subscribers with no recharge records:", len(subscribers_without_recharge))
print("All successful recharge counts are zero:", (subscribers_without_recharge["n_success_6m"] == 0).all())
print("All failed recharge counts are zero:", (subscribers_without_recharge["n_failed_6m"] == 0).all())

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]
features = numeric_features + categorical_features
X = subscribers[features]
y = subscribers["churned"]

# Keep the two leakage columns separately for the experiment
leakage_columns = [
    "next_cycle_recharge_inr",
    "closure_request_logged"
]

X_with_leakage = subscribers[features + leakage_columns]

# First split: separate the test set

X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Second split: separate training and validation sets

X_train, X_val, y_train, y_val = train_test_split( X_train_val,y_train_val,test_size=0.25,stratify=y_train_val,random_state=42)

# Display the number of subscribers in each set
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))


# Display the number of churners in each set

print("Training churners:", y_train.sum())
print("Validation churners:", y_val.sum())
print("Test churners:", y_test.sum())

# Define the leakage columns
numeric_leakage = ["next_cycle_recharge_inr"]

categorical_leakage = ["closure_request_logged"]

# Combine the numeric and categorical leakage features
all_numeric = numeric_features + numeric_leakage
all_categorical = categorical_features + categorical_leakage

# Preprocessing for numeric features
numeric_preprocessing = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler())])

# Preprocessing for categorical features
categorical_preprocessing = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])

# Combine both preprocessing steps
preprocessor = ColumnTransformer(transformers=[("num", numeric_preprocessing, all_numeric),("cat", categorical_preprocessing, all_categorical)])

# Select training and validation data with leakage columns
X_train_leak = X_with_leakage.loc[X_train.index]
X_val_leak = X_with_leakage.loc[X_val.index]

# Create the Random Forest model
rf_model = RandomForestClassifier(n_estimators=100,random_state=42)

# Combine preprocessing and the Random Forest model
rf_pipeline = Pipeline(steps=[("preprocessor", preprocessor),("model", rf_model)])

# Train the model using training data
rf_pipeline.fit(X_train_leak, y_train)

# Predict churn using the validation data
y_val_pred_leak = rf_pipeline.predict(X_val_leak)

# Calculate accuracy
accuracy_leak = accuracy_score(y_val, y_val_pred_leak)

# Calculate churn F1 score
f1_leak = f1_score(y_val, y_val_pred_leak)

# Display the results
print("\nRandom Forest with leakage:")
print("Validation accuracy:", round(accuracy_leak, 3))
print("Validation churn F1:", round(f1_leak, 3))

# Preprocessing without leakage
numeric_preprocessing_clean = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")),("scaler", StandardScaler())])

categorical_preprocessing_clean = Pipeline(steps=[ ("imputer", SimpleImputer(strategy="most_frequent")),
("encoder", OneHotEncoder(handle_unknown="ignore"))])

preprocessor_clean = ColumnTransformer( transformers=[("num", numeric_preprocessing_clean, numeric_features),("cat", categorical_preprocessing_clean, categorical_features)])

# Select the permitted training and validation features
X_train_clean = X_train[numeric_features + categorical_features]
X_val_clean = X_val[numeric_features + categorical_features]

# Create the Random Forest model without leakage
rf_model_clean = RandomForestClassifier(n_estimators=100,random_state=42)

# Create the pipeline
rf_pipeline_clean = Pipeline(steps=[("preprocessor", preprocessor_clean), ("model", rf_model_clean)])

# Train using permitted features only
rf_pipeline_clean.fit(X_train_clean, y_train)

# Inspect the preprocessing output
preprocessor_fitted = rf_pipeline_clean.named_steps["preprocessor"]

transformed_train = preprocessor_fitted.transform(X_train_clean)

print("Transformed training shape:", transformed_train.shape)
print("Number of output features:", len(preprocessor_fitted.get_feature_names_out()))

# Predict churn on validation data
y_val_pred_clean = rf_pipeline_clean.predict(X_val_clean)

# Calculate accuracy
accuracy_clean = accuracy_score(y_val, y_val_pred_clean)

# Calculate churn F1
f1_clean = f1_score(y_val, y_val_pred_clean)

# Display results
print("\nRandom Forest without leakage:")
print("Validation accuracy:", round(accuracy_clean, 3))
print("Validation churn F1:", round(f1_clean, 3))

# Get the preprocessing step from the trained pipeline
preprocessor_fitted = rf_pipeline_clean.named_steps["preprocessor"]

# Apply preprocessing to the training data
transformed_train = preprocessor_fitted.transform(X_train_clean)

# Display the number of rows and columns
print("Transformed training shape:", transformed_train.shape)

# Display the total number of output columns
print("Number of output features:", len(preprocessor_fitted.get_feature_names_out()))


# Find the learned median age
numeric_pipeline = preprocessor_fitted.named_transformers_["num"]

imputer = numeric_pipeline.named_steps["imputer"]

age_position = numeric_features.index("age")

print("Learned median age:", imputer.statistics_[age_position])

# Get the scaler from the numeric pipeline
scaler = numeric_pipeline.named_steps["scaler"]

# Find the position of tenure_months
tenure_position = numeric_features.index("tenure_months")

# Print the mean tenure learned by the scaler
print("Scaler mean tenure:", scaler.mean_[tenure_position])

# Calculate the mean tenure using the complete subscriber dataset
print("Full-data mean tenure:", subscribers["tenure_months"].mean())

# Check missing values after preprocessing
print("Missing values after preprocessing:", pd.isna(transformed_train).sum())

# Task 4: Majority class baseline

y_val_pred_baseline = [0] * len(y_val)

baseline_accuracy = accuracy_score(y_val, y_val_pred_baseline)
baseline_f1 = f1_score(y_val, y_val_pred_baseline)

print("Majority baseline accuracy:", round(baseline_accuracy, 3))
print("Majority baseline churn F1:", round(baseline_f1, 3))

# Logistic Regression model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score

logistic_model = LogisticRegression(max_iter=1000)

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor_clean),
    ("model", logistic_model)
])

# Train the model
logistic_pipeline.fit(X_train_clean, y_train)

# Predict churn on validation data
y_val_pred_logistic = logistic_pipeline.predict(X_val_clean)

# Calculate evaluation metrics
logistic_accuracy = accuracy_score(y_val, y_val_pred_logistic)
logistic_precision = precision_score(y_val, y_val_pred_logistic)
logistic_recall = recall_score(y_val, y_val_pred_logistic)
logistic_f1 = f1_score(y_val, y_val_pred_logistic)

print("Logistic Regression accuracy:", round(logistic_accuracy, 3))
print("Logistic Regression precision:", round(logistic_precision, 3))
print("Logistic Regression recall:", round(logistic_recall, 3))
print("Logistic Regression churn F1:", round(logistic_f1, 3))

# Unrestricted Decision Tree
from sklearn.tree import DecisionTreeClassifier

decision_tree = DecisionTreeClassifier(random_state=42)

decision_tree_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor_clean),
    ("model", decision_tree)
])

# Train the model
decision_tree_pipeline.fit(X_train_clean, y_train)

# Predict on training and validation data
y_train_pred_tree = decision_tree_pipeline.predict(X_train_clean)
y_val_pred_tree = decision_tree_pipeline.predict(X_val_clean)

# Calculate metrics
tree_train_accuracy = accuracy_score(y_train, y_train_pred_tree)
tree_val_f1 = f1_score(y_val, y_val_pred_tree)

print("Decision Tree training accuracy:", round(tree_train_accuracy, 3))
print("Decision Tree validation churn F1:", round(tree_val_f1, 3))

# Random Forest model

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor_clean),
    ("model", random_forest)
])

# Train the model
random_forest_pipeline.fit(X_train_clean, y_train)

# Predict on training and validation data
y_train_pred_rf = random_forest_pipeline.predict(X_train_clean)
y_val_pred_rf = random_forest_pipeline.predict(X_val_clean)

# Calculate metrics
rf_train_accuracy = accuracy_score(y_train, y_train_pred_rf)
rf_val_f1 = f1_score(y_val, y_val_pred_rf)

print("Random Forest training accuracy:", round(rf_train_accuracy, 3))
print("Random Forest validation churn F1:", round(rf_val_f1, 3))

# Decision Tree max_depth experiment

for depth in range(1, 11):

    tree = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    tree_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor_clean),
        ("model", tree)
    ])

    tree_pipeline.fit(X_train_clean, y_train)

    train_predictions = tree_pipeline.predict(X_train_clean)
    val_predictions = tree_pipeline.predict(X_val_clean)

    train_accuracy = accuracy_score(y_train, train_predictions)
    val_f1 = f1_score(y_val, val_predictions)

    print(
        "Depth:", depth,
        "| Training accuracy:", round(train_accuracy, 3),
        "| Validation churn F1:", round(val_f1, 3)
    )


# Task 5: Logistic Regression cross-validation

logistic_cv_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor_clean),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

# Create five-fold stratified cross-validation
cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
# Set up GridSearchCV for Logistic Regression
logistic_grid_search = GridSearchCV(
    estimator=logistic_cv_pipeline,
    param_grid=logistic_param_grid,
    scoring="f1",
    cv=cross_validation
)

# Train Logistic Regression using five-fold cross-validation
logistic_grid_search.fit(X_train_clean, y_train)

# Display the best Logistic Regression settings and scores
print("Logistic Regression best parameters:", logistic_grid_search.best_params_)
print("Logistic Regression best mean CV F1:", round(logistic_grid_search.best_score_, 3))
print(
    "Logistic Regression CV F1 standard deviation:",
    round(logistic_grid_search.cv_results_["std_test_score"][logistic_grid_search.best_index_], 3)
)

# Task 5: Random Forest cross-validation

rf_cv_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor_clean),
    ("model", RandomForestClassifier(random_state=42))
])

rf_param_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

# Set up GridSearchCV for Random Forest
rf_grid_search = GridSearchCV(
    estimator=rf_cv_pipeline,
    param_grid=rf_param_grid,
    scoring="f1",
    cv=cross_validation
)

print("Starting Random Forest GridSearchCV...")
# Train Random Forest using five-fold cross-validation
rf_grid_search.fit(X_train_clean, y_train)

print("Random Forest GridSearchCV completed.")

print("Random Forest best parameters:", rf_grid_search.best_params_)

print("Random Forest best mean CV F1:", round(rf_grid_search.best_score_, 3))
print(
    "Random Forest CV F1 standard deviation:",
    round(rf_grid_search.cv_results_["std_test_score"][rf_grid_search.best_index_], 3)
)

# Task 6: Find the best threshold using validation data

import numpy as np

thresholds = [round(float(value), 2) for value in np.arange(0.10, 0.91, 0.05)]

print("Thresholds to test:", thresholds)

# Get churn probabilities for validation data

best_logistic_model = logistic_grid_search.best_estimator_
best_rf_model = rf_grid_search.best_estimator_

logistic_val_probabilities = best_logistic_model.predict_proba(X_val_clean)[:, 1]
rf_val_probabilities = best_rf_model.predict_proba(X_val_clean)[:, 1]

print("Logistic validation probabilities:", len(logistic_val_probabilities))
print("Random Forest validation probabilities:", len(rf_val_probabilities))


# Calculate business cost for each threshold

for threshold in thresholds:
    logistic_predictions = (logistic_val_probabilities >= threshold).astype(int)
    rf_predictions = (rf_val_probabilities >= threshold).astype(int)

    logistic_fn = ((y_val == 1) & (logistic_predictions == 0)).sum()
    logistic_fp = ((y_val == 0) & (logistic_predictions == 1)).sum()

    rf_fn = ((y_val == 1) & (rf_predictions == 0)).sum()
    rf_fp = ((y_val == 0) & (rf_predictions == 1)).sum()

    logistic_cost = (logistic_fn * 1200) + (logistic_fp * 300)
    rf_cost = (rf_fn * 1200) + (rf_fp * 300)

    print(
        "Threshold:", threshold,
        "| Logistic cost: INR", logistic_cost,
        "| Random Forest cost: INR", rf_cost
    )


# Get churn probabilities for test data

logistic_test_probabilities = best_logistic_model.predict_proba(X_test[features])[:, 1]
rf_test_probabilities = best_rf_model.predict_proba(X_test[features])[:, 1]

print("Logistic test probabilities:", len(logistic_test_probabilities))
print("Random Forest test probabilities:", len(rf_test_probabilities))

# Apply the selected thresholds to test probabilities

logistic_test_predictions = (
    logistic_test_probabilities >= 0.20
).astype(int)

rf_test_predictions = (
    rf_test_probabilities >= 0.30
).astype(int)

print("Logistic test predictions:", len(logistic_test_predictions))
print("Random Forest test predictions:", len(rf_test_predictions))

# Calculate confusion matrices for test data

from sklearn.metrics import confusion_matrix

logistic_cm = confusion_matrix(y_test, logistic_test_predictions)
rf_cm = confusion_matrix(y_test, rf_test_predictions)

logistic_tn, logistic_fp, logistic_fn, logistic_tp = logistic_cm.ravel()
rf_tn, rf_fp, rf_fn, rf_tp = rf_cm.ravel()

print("Logistic Regression confusion matrix:")
print("TN:", logistic_tn)
print("FP:", logistic_fp)
print("FN:", logistic_fn)
print("TP:", logistic_tp)

print("Random Forest confusion matrix:")
print("TN:", rf_tn)
print("FP:", rf_fp)
print("FN:", rf_fn)
print("TP:", rf_tp)

# Calculate test performance metrics

from sklearn.metrics import precision_score, recall_score, f1_score

logistic_precision_test = precision_score(y_test, logistic_test_predictions)
logistic_recall_test = recall_score(y_test, logistic_test_predictions)
logistic_f1_test = f1_score(y_test, logistic_test_predictions)

rf_precision_test = precision_score(y_test, rf_test_predictions)
rf_recall_test = recall_score(y_test, rf_test_predictions)
rf_f1_test = f1_score(y_test, rf_test_predictions)

# Calculate business cost

logistic_test_cost = (logistic_fn * 1200) + (logistic_fp * 300)
rf_test_cost = (rf_fn * 1200) + (rf_fp * 300)

print("Logistic Regression test results:")
print("Precision:", round(logistic_precision_test, 3))
print("Recall:", round(logistic_recall_test, 3))
print("F1:", round(logistic_f1_test, 3))
print("Business cost: INR", logistic_test_cost)

print("Random Forest test results:")
print("Precision:", round(rf_precision_test, 3))
print("Recall:", round(rf_recall_test, 3))
print("F1:", round(rf_f1_test, 3))
print("Business cost: INR", rf_test_cost)

# Task 7: Explain the selected Random Forest model

selected_model = rf_grid_search.best_estimator_

# Get the trained Random Forest model
rf_final_model = selected_model.named_steps["model"]

# Get feature names after preprocessing
feature_names = selected_model.named_steps["preprocessor"].get_feature_names_out()

# Get feature importance values
feature_importances = rf_final_model.feature_importances_

# Create a table of feature names and importance values
importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": feature_importances
})

# Sort from highest to lowest importance
importance_table = importance_table.sort_values(
    by="importance",
    ascending=False
)

print("Top 5 Random Forest features:")
print(importance_table.head(5))

# Get the best Logistic Regression model

best_logistic_model = logistic_grid_search.best_estimator_

# Get the trained Logistic Regression model
logistic_final_model = best_logistic_model.named_steps["model"]

# Get feature names after preprocessing
logistic_feature_names = (
    best_logistic_model.named_steps["preprocessor"].get_feature_names_out()
)

# Get coefficient values
logistic_coefficients = logistic_final_model.coef_[0]

# Create a table of feature names and coefficients
coefficient_table = pd.DataFrame({
    "feature": logistic_feature_names,
    "coefficient": logistic_coefficients
})

# Sort by absolute coefficient value
coefficient_table["absolute_coefficient"] = (
    coefficient_table["coefficient"].abs()
)

coefficient_table = coefficient_table.sort_values(
    by="absolute_coefficient",
    ascending=False
)

print("Top Logistic Regression coefficients:")
print(coefficient_table.head(10))

# Display selected Logistic Regression coefficients with their signs

selected_features = [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m",
    "cat__auto_renew_Yes",
    "cat__auto_renew_No"
]

print("Selected Logistic Regression coefficients:")
print(
    coefficient_table[
        coefficient_table["feature"].isin(selected_features)
    ][["feature", "coefficient"]]
)

# Save the selected Random Forest model

selected_model = rf_grid_search.best_estimator_

joblib.dump(selected_model, "outputs/churn_model.joblib")

print("Selected Random Forest model saved successfully.")

# Load the saved Random Forest model

loaded_model = joblib.load("outputs/churn_model.joblib")

# Compare predictions before and after loading

original_predictions = (
    selected_model.predict_proba(X_test)[:, 1] >= 0.30
).astype(int)

loaded_predictions = (
    loaded_model.predict_proba(X_test)[:, 1] >= 0.30
).astype(int)

print(
    "Predictions match after loading:",
    np.array_equal(original_predictions, loaded_predictions)
)

# Create test scores for all test subscribers

churn_probability = loaded_model.predict_proba(X_test)[:, 1]

churned = (churn_probability >= 0.30).astype(int)

test_scores = pd.DataFrame({
    "subscriber_id": subscribers.loc[X_test.index, "subscriber_id"],
    "churn_probability": churn_probability,
    "churned": churned
})

test_scores.to_csv("outputs/test_scores.csv", index=False)

print("Test scores saved successfully.")
print("Test scores shape:", test_scores.shape)
print("Test scores columns:", test_scores.columns.tolist())