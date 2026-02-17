from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile", temperature=0
)

schema_description = """
You are a SQL expert for MariaDB.

Database: ecommerce_db

ONLY use the following tables and columns.

Tables:

orders(
    order_id,
    created_at,
    website_session_id,
    user_id,
    primary_product_id,
    items_purchased,
    price_usd,
    cogs_usd
)

order_items(
    order_item_id,
    created_at,
    order_id,
    product_id,
    is_primary_item,
    price_usd,
    cogs_usd
)

order_item_refunds(
    order_item_refund_id,
    created_at,
    order_item_id,
    order_id,
    refund_amount_usd
)

products(
    product_id,
    created_at,
    product_name
)

website_sessions(
    website_session_id,
    created_at,
    user_id,
    is_repeat_session,
    utm_source,
    utm_campaign,
    utm_content,
    device_type,
    http_referer
)

website_pageviews(
    website_pageview_id,
    created_at,
    website_session_id,
    pageview_url
)

CRITICAL RULES:
- DO NOT invent columns.
- DO NOT use columns not listed above.
- If unsure, use items_purchased from orders.
- Generate ONLY valid MariaDB SQL.
- No explanations.
"""


def generate_sql(user_question):
    prompt = f"""
{schema_description}

User Question:
{user_question}

SQL:
"""

    response = llm.invoke(prompt)
    sql = response.content.strip()

    # 🔥 Remove markdown formatting if present
    sql = sql.replace("```sql", "").replace("```", "").strip()

    return sql


def validate_sql(sql_query):
    forbidden_keywords = ["DROP", "DELETE", "UPDATE", "ALTER", "INSERT"]

    for word in forbidden_keywords:
        if word in sql_query.upper():
            raise ValueError("Unsafe SQL detected.")

    return True


def explain_result(user_question, sql_query, sql_result):
    if len(sql_result) > 100:
        sql_result = sql_result[:100]

    explanation_prompt = f"""
You are a senior data analyst.

User Question:
{user_question}

SQL Executed:
{sql_query}

SQL Result:
{sql_result}

Explain the result in a clear, accurate, professional business sentence.
Be concise.
If it's a number, format nicely (e.g., 32,313 or $2.4M).
"""

    response = llm.invoke(explanation_prompt)
    return response.content.strip()
