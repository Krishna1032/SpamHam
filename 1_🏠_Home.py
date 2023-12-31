from attr import s
from streamlit_lottie import st_lottie
import streamlit as st
import json
import numpy as np
from utils import load_lottie
import pydeck as pdk
import pandas as pd


# from email_extract import parse_email  # Assuming you have a function to parse email
accuracy_values = {
    "Logistic Regression": 0.85,
    "Random Forest": 0.92,
    "SVM": 0.88,
    "Bagging Classifier": 0.89,
    "Naive Bayes": 0.81,
    "Decision tree": 0.90,
}

data = pd.DataFrame(list(accuracy_values.items()), columns=["Classifier", "Accuracy"])
data.set_index("Classifier", inplace=True)


def main():
    st.set_page_config(page_title="SpamHam", page_icon=":ninja:", layout="wide")

    st.markdown("# Chart Type")
    st.sidebar.header("Chart Type")
    options = st.sidebar.radio(
        "Charts", options=["Bar Chart", "Line Chart", "Scatter Chart"]
    )
    with st.container():
        left, middle, right = st.columns([5, 2, 3])
        with left:
            st.title("SpamHam 📈")
            st.write("Welcome to the Spam Classifier Web App!")
            st.write("##")
            option = st.selectbox("Choose a model:", ["Option 1", "Option 2"])

        with right:
            st.write("##")
            lottie_animation = load_lottie("./animation/email.json")
            st_lottie(lottie_animation, height=300, width=300, key="email")

    if options == "Bar Chart":
        st.subheader("Accuracy")
        st.bar_chart(data, color="#1ac9e6")

        with st.container():
            col1, col2 = st.columns(2, gap="large")

            col1.subheader("Precision")
            col1.bar_chart(data, color="#1de4bd")

            col2.subheader("Recall")
            col2.bar_chart(data, color="#eb548c")

    if options == "Line Chart":
        st.subheader("Accuracy")
        st.line_chart(data, color="#1ac9e6")

        with st.container():
            col1, col2 = st.columns(2, gap="large")

            col1.subheader("Precision")
            col1.line_chart(data, color="#1de4bd")

            col2.subheader("Recall")
            col2.line_chart(data, color="#eb548c")
    if options == "Scatter Chart":
        st.subheader("Accuracy")
        st.scatter_chart(data, color="#001bfe")

        with st.container():
            col1, col2 = st.columns(2, gap="large")

            col1.subheader("Precision")
            col1.scatter_chart(data, color="#fe019a")

            col2.subheader("Recall")
            col2.scatter_chart(data, color="#fe6500")


if __name__ == "__main__":
    main()
