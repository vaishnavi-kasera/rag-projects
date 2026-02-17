# from db_connection import run_query

# result = run_query("SELECT COUNT(*) AS total_orders FROM orders;")

# total_orders = result.iloc[0]["total_orders"]

# print(f"There are {total_orders:,} total orders in the system.")

from ai_sql_engine import generate_sql, explain_result
from db_connection import run_query

question = "What is total revenue?"

# Step 1: Generate SQL
sql_query = generate_sql(question)

print("\nGenerated SQL:")
print(sql_query)

# Step 2: Run SQL
result = run_query(sql_query)

# Convert dataframe to simple value/string
result_value = result.to_string(index=False)

# Step 3: Let AI explain it
business_answer = explain_result(question, sql_query, result_value)

print("\n📊 Business Explanation:")
print(business_answer)
