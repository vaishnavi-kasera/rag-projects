import streamlit as st
from ai_sql_engine import generate_sql, explain_result
from ai_sql_engine import validate_sql
from db_connection import run_query

st.set_page_config(page_title="DataWhisper AI", layout="wide")

st.title("📊 DataWhisper – AI Analytics Copilot")
st.markdown("Ask business questions about your ecommerce database.")

# User input
user_question = st.text_input("💬 Ask your question")

if user_question:
    with st.spinner("🧠 Generating SQL..."):
        sql_query = generate_sql(user_question)

    with st.spinner("⚡ Validating query..."):
        validate_sql(sql_query)

    with st.spinner("⚡ Executing query..."):
        try:
            result = run_query(sql_query)
        except Exception as e:
            fixed_sql = generate_sql(
                f"The previous SQL failed with error: {e}. Fix it."
            )
            result = run_query(fixed_sql)

    result_value = result.to_string(index=False)

    with st.spinner("📈 Generating explanation..."):
        explanation = explain_result(user_question, sql_query, result_value)

    # ---------------------------------
    # DISPLAY RESULTS
    # ---------------------------------
    st.subheader("📌 Business Answer")
    st.success(explanation)

    st.subheader("🛠 Generated SQL")
    st.code(sql_query, language="sql")

    with st.expander("📄 Raw SQL Result"):
        if len(result_value) > 10000:
            st.warning(
                f"Dataset contains {len(result.index)} rows. Showing first 100 rows for display."
            )
            st.dataframe(result.head(100))
            st.caption(
                f"Total rows: {len(result.index)} | Truncated for token efficiency"
            )
        else:
            st.dataframe(result)
