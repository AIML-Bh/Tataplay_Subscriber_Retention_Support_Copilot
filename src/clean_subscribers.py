import pandas as pd
s = "data/raw/subscribers.csv" #original Subscriber data
df = pd.read_csv(s)
print("Original dataset Shape: ", df.shape)

# Remove exact duplicate rows
df = df.drop_duplicates()
print("Shape of the dataset after removing duplicates: ", df.shape)

# Standardise city names
map_city = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras" : "Chennai",
    "calcutta" : "Kolkata",
    "new delhi" : "Delhi",
    "hyd": "Hyderabad"
}

df['city'] = df['city'].str.strip().str.lower().replace(map_city).str.title()            #trim and make lower case and replace with the mapped city names


print("Unique cities: ", df['city'].unique())  #Display the distinct city names

# Standardise auto_renew values
map_auto_renew = {
    "yes" : "Yes",
    "y": "Yes",
    "no" : "No",
    "n" : "No"
}
df['auto_renew'] = df['auto_renew'].str.strip().str.lower().replace(map_auto_renew)

print("Auto renew counts: ", df['auto_renew'].value_counts())

# Convert ages outside 10–100 into missing values
df.loc[(df["age"] < 10) | (df["age"] > 100), "age"] = pd.NA

# Display the number of missing ages
print("Missing age values after cleaning:", df["age"].isnull().sum())


print("\nCity counts:")  # Display final city counts
print(df["city"].value_counts())


print("\nAuto-renew counts:")      # Display auto-renew counts
print(df["auto_renew"].value_counts())


print("\nMissing age:", df["age"].isnull().sum())   ## Check missing values
print("Missing payment mode:", df["payment_mode"].isna().sum())


print("\nChurned subscribers:", df["churned"].sum())       # Check churn count and percentage
print("Churn percentage:", round(df["churned"].mean() * 100, 2), "%")


output_file = "data/clean/subscribers.csv"       # Save cleaned subscriber data
df.to_csv(output_file, index=False)

print("Cleaned file saved:", output_file)
print("Final dataset shape:", df.shape)