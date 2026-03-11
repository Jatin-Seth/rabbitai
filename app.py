import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import google.generativeai as genai

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Talking Rabbitt",
    page_icon="🐰",
    layout="wide"
)

# -----------------------------
# GEMINI API CONFIG
# -----------------------------
genai.configure(api_key="AIzaSyBR8y8xSvxFVqWyS-Mq1v_Rur_d8l2Jp74")

model = genai.GenerativeModel("gemini-2.5-flash-lite")

# -----------------------------
# HEADER
# -----------------------------
st.title("🐰 Talking Rabbitt")
st.caption("Conversational Intelligence for Business Data")

st.divider()

# -----------------------------
# FILE UPLOAD
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload your business dataset (CSV)",
    type=["csv"]
)

# -----------------------------
# WHEN DATA IS UPLOADED
# -----------------------------
if uploaded_file:

    df = pd.read_csv(uploaded_file)

    # -----------------------------
    # QUICK METRICS
    # -----------------------------
    st.subheader("📊 Quick Metrics")

    col1, col2, col3 = st.columns(3)

    if "Revenue" in df.columns:
        col1.metric("Total Revenue", df["Revenue"].sum())

    if "Region" in df.columns:
        col2.metric("Regions", df["Region"].nunique())

    if "Product" in df.columns:
        col3.metric("Products", df["Product"].nunique())

    st.divider()

    # -----------------------------
    # DATASET PREVIEW
    # -----------------------------
    st.subheader("📄 Dataset Preview")

    col1, col2 = st.columns([3,1])

    with col1:
        st.dataframe(df)

    with col2:
        st.metric("Rows", len(df))
        st.metric("Columns", len(df.columns))

    st.divider()

    # -----------------------------
    # QUESTION INPUT
    # -----------------------------
    question = st.text_input("Ask a question about your data")

    if question:

        prompt = f"""
        You are a senior business data analyst.

        Dataset columns:
        {list(df.columns)}

        Sample rows:
        {df.head().to_string()}

        User Question:
        {question}

        Respond with ONLY:

        Answer:
        <one sentence answer>

        Insight:
        <one short business insight>
        """

        response = model.generate_content(prompt)

        # -----------------------------
        # DISPLAY INSIGHT
        # -----------------------------
        st.subheader("🧠 Insight")

        st.success(response.text)

        # -----------------------------
        # AUTOMATIC VISUALIZATION
        # -----------------------------
        numeric_cols = df.select_dtypes(include="number").columns
        categorical_cols = df.select_dtypes(include="object").columns

        if len(numeric_cols) > 0 and len(categorical_cols) > 0:

            metric = numeric_cols[0]
            category = categorical_cols[0]

            chart_data = df.groupby(category)[metric].sum().sort_values()

            fig, ax = plt.subplots()

            chart_data.plot(
                kind="barh",
                ax=ax,
                color="#6C63FF"
            )

            ax.set_title(f"{metric} by {category}")
            ax.set_xlabel(metric)

            st.subheader("📈 Visualization")

            st.pyplot(fig)


        st.success("Insight generated successfully!")
