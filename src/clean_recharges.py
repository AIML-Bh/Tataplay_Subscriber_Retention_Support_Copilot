import pandas as pd
r="data/raw/recharges.csv"     # original recharge data
df=pd.read_csv(r)
print("original recharge dataset shape:", df.shape)

#Remove exact duplicate values
df = df.drop_duplicates()
print("Shape after removing duplicates:",df.shape)

# Load the cleaned subscriber data
subscribers = pd.read_csv("data/clean/subscribers.csv")

#  valid subscribers recharge records
df = df[df["subscriber_id"].isin(subscribers["subscriber_id"])]

print("Valid subscribers:",df.shape[0])

# Lower case Status
df["status"] = df["status"].str.strip().str.lower()
print("\nRecharge status counts:")
print(df["status"].value_counts())

# Convert recharge amounts into numbers
df["amount_inr"] = pd.to_numeric(df["amount_inr"], errors="coerce")


# monthly recharge amounts from subscriber data
df = df.merge(subscribers[["subscriber_id", "monthly_recharge_inr"]], on="subscriber_id")

# Count amounts that need correction
print("Amounts to correct:", df["amount_inr"].isna().sum())

# Replace invalid amounts with monthly recharge amounts
df["amount_inr"] = df["amount_inr"].fillna(df["monthly_recharge_inr"])


# Remove the extra column
df = df.drop(columns=["monthly_recharge_inr"])


# Parse dates
df["recharge_date"] = pd.to_datetime(df["recharge_date"])

# Save cleaned recharge data
output_file = "data/clean/recharges.csv"

df.to_csv(output_file, index=False)

print("Cleaned recharge file saved:", output_file)
print("Final dataset shape:", df.shape)

# Sum of successful recharge amount
total_revenue = df[df["status"] == "success"]["amount_inr"].sum()

print("Total successful recharge amount:", total_revenue)