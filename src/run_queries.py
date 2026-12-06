import pandas as pd
import sqlite3

# Connect to the SQLite database
connection = sqlite3.connect("data/tataplay.db")

# Read the SQL file
with open("sql/queries.sql", "r") as file:
    sql_content = file.read()

# Separate the four SQL queries
queries = sql_content.split(";")

# Run each query and display its results
for number, query in enumerate(queries, start=1):

    if query.strip():
        print("\n" + "=" * 50)
        print("QUERY", number)
        print("=" * 50)

        result = pd.read_sql_query(query, connection)

        print("Number of rows:", len(result))
        print(result.head(10).to_string(index=False))

print("\nQ2 verification:")
print(pd.read_sql_query(
    "SELECT COUNT(*) AS zero_tenure_count FROM subscribers s "
    "LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id "
    "AND r.status = 'success' "
    "WHERE r.recharge_id IS NULL AND s.tenure_months = 0",
    connection
))

print("\nQ3 verification: Top-ranked subscribers by city")
print(pd.read_sql_query("""
    WITH totals AS (
        SELECT s.city, s.subscriber_id, SUM(r.amount_inr) AS total_amount
        FROM subscribers s
        INNER JOIN recharges r ON s.subscriber_id = r.subscriber_id
        WHERE r.status = 'success'
        GROUP BY s.city, s.subscriber_id
    ),
    rankings AS (
        SELECT city, subscriber_id, total_amount,
               RANK() OVER (PARTITION BY city ORDER BY total_amount DESC) AS city_rank
        FROM totals
    )
    SELECT city, COUNT(*) AS rank_one_count
    FROM rankings
    WHERE city_rank = 1
    GROUP BY city
    ORDER BY city
""", connection))


# Verify Q3: First four subscribers in Kolkata
print("\nQ3 verification: First four Kolkata subscribers")

print(pd.read_sql_query("""
    SELECT
        city,
        subscriber_id,
        total_amount,
        rank_position,
        dense_rank_position,
        row_number_position
    FROM (
        SELECT
            s.city,
            s.subscriber_id,
            SUM(r.amount_inr) AS total_amount,

            RANK() OVER (
                PARTITION BY s.city
                ORDER BY SUM(r.amount_inr) DESC
            ) AS rank_position,

            DENSE_RANK() OVER (
                PARTITION BY s.city
                ORDER BY SUM(r.amount_inr) DESC
            ) AS dense_rank_position,

            ROW_NUMBER() OVER (
                PARTITION BY s.city
                ORDER BY SUM(r.amount_inr) DESC, s.subscriber_id
            ) AS row_number_position

        FROM subscribers s
        INNER JOIN recharges r
            ON s.subscriber_id = r.subscriber_id

        WHERE r.status = 'success'
        GROUP BY s.city, s.subscriber_id
    )
    WHERE city = 'Kolkata'
    ORDER BY row_number_position
    LIMIT 4
""", connection).to_string(index=False))

# Q1 verification using pandas groupby

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

q1_data = recharges[recharges["status"] == "success"]

q1_data = q1_data.merge(
    subscribers[["subscriber_id", "plan_id"]],
    on="subscriber_id"
)

q1_data = q1_data.merge(
    plans[["plan_id", "plan_name"]],
    on="plan_id"
)

grouped_data = q1_data.groupby("plan_name").agg(
    total_revenue=("amount_inr", "sum"),
    average_revenue=("amount_inr", "mean"),
    subscriber_count=("subscriber_id", "nunique")
)

print("\nQ1 pandas groupby verification:")
print(grouped_data.loc["Premium"].round(2))

# Close the database connection
connection.close()