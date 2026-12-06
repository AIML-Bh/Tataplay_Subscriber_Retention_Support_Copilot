import pandas as pd
import sqlite3
#Using cleaned CSV files
subscribers=pd.read_csv("data/clean/subscribers.csv")
recharges=pd.read_csv("data/clean/recharges.csv")
plans=pd.read_csv("data/clean/plans.csv")

#Create SQLite database
connection = sqlite3.connect("data/tataplay.db")

#storing the datasets as database tables
subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
recharges.to_sql("recharges", connection, if_exists="replace", index=False)
plans.to_sql("plans", connection, if_exists="replace", index=False)



print("Database created successfully!")
print("Three tables stored: subscribers, recharges, plans")

cursor = connection.cursor()
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")

print("\nTables in database:")
print(cursor.fetchall())

connection.close()