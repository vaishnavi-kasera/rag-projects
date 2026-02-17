from sqlalchemy import create_engine
import pandas as pd

DB_USER = "root"
DB_PASSWORD = "root"
DB_HOST = "localhost"
DB_PORT = "3300"
DB_NAME = "ecommerce_db"

engine = create_engine(
    f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)


def run_query(query):
    with engine.connect() as connection:
        result = pd.read_sql(query, connection)
    return result
