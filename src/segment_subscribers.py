import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Read the clean subscriber data
project_folder = Path(__file__).resolve().parent.parent

subscribers = pd.read_csv(
    project_folder / "data" / "clean" / "subscribers.csv"
)

# Select the three columns required for K-means
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = subscribers[features]

print("Total subscribers:", len(subscribers))
print("Selected features:", features)
print("Feature data shape:", X.shape)

# Standardise the selected features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Scaled data shape:", X_scaled.shape)
print("Scaled feature means:", X_scaled.mean(axis=0))

# Test K-means for K values from 2 to 8
results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, cluster_labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })

# Display the results
results_df = pd.DataFrame(results)

print("\nK-means Results:")
print(results_df.round(3).to_string(index=False))

# Fit the final K-means model with K=4
chosen_k = 4

kmeans = KMeans(
    n_clusters=chosen_k,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(X_scaled)

print("\nChosen K:", chosen_k)
print("Subscribers assigned:", len(subscribers))
print("Number of segments:", subscribers["segment_id"].nunique())

# Fit the final K-means model with K=4
chosen_k = 4

kmeans = KMeans(
    n_clusters=chosen_k,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(X_scaled)

print("\nChosen K:", chosen_k)
print("Subscribers assigned:", len(subscribers))
print("Number of segments:", subscribers["segment_id"].nunique())

# Profile each segment
segment_profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours_watched=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

# Display segment profile
print("\nSegment Profile:")
print(segment_profile.round(2).to_string(index=False))

# Assign business names to the four segments
segment_names = {
    0: "Light Viewers",
    1: "Loyal Regular Viewers",
    2: "Premium",
    3: "At-Risk"
}

subscribers["segment_name"] = subscribers["segment_id"].map(segment_names)

print("\nSegment Names:")
print(subscribers[["segment_id", "segment_name"]].drop_duplicates().sort_values("segment_id").to_string(index=False))

# Assign a new subscriber by hand
new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

# Scale the new subscriber using the fitted scaler
new_subscriber_scaled = scaler.transform(new_subscriber)

# Calculate distance from each cluster centre
distances = kmeans.transform(new_subscriber_scaled)[0]

print("\nDistances to each segment:")
for segment_id, distance in enumerate(distances):
    print(segment_id, segment_names[segment_id], round(distance, 4))

# Find the nearest segment by hand
nearest_segment = distances.argmin()

print("\nNearest segment by hand:", nearest_segment)
print("Segment name:", segment_names[nearest_segment])

# Confirm using K-means predict
predicted_segment = kmeans.predict(new_subscriber_scaled)[0]

print("K-means predicted segment:", predicted_segment)
print("Hand calculation matches prediction:", nearest_segment == predicted_segment)

# Save subscriber segment assignments
output_folder = project_folder / "outputs"
output_folder.mkdir(exist_ok=True)

segments = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments.to_csv(output_folder / "segments.csv", index=False)

print("\nSegment file saved successfully.")
print("Total rows:", len(segments))
print("Total columns:", len(segments.columns))
print("Columns:", list(segments.columns))

# Calculate correlation matrix
correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[correlation_features].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix.round(3).to_string())

# Find pairs with absolute correlation above 0.9
print("\nPairs with absolute correlation above 0.9:")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                correlation_features[i],
                "-",
                correlation_features[j],
                ":",
                round(correlation, 3)
            )