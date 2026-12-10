import streamlit as st
import requests
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Date Fruit Classification",
    page_icon="🍇",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict"

# Dataset features
feature_names = [
    "AREA", "PERIMETER", "MAJOR_AXIS", "MINOR_AXIS",
    "ECCENTRICITY", "EQDIASQ", "SOLIDITY", "CONVEX_AREA",
    "EXTENT", "ASPECT_RATIO", "ROUNDNESS",
    "COMPACTNESS", "SHAPEFACTOR_1", "SHAPEFACTOR_2",
    "SHAPEFACTOR_3", "SHAPEFACTOR_4", "MeanRR",
    "MeanRG", "MeanRB", "StdDevRR", "StdDevRG",
    "StdDevRB", "SkewRR", "SkewRG", "SkewRB",
    "KurtosisRR", "KurtosisRG", "KurtosisRB",
    "EntropyRR", "EntropyRG", "EntropyRB",
    "ALLdaub4RR", "ALLdaub4RG", "ALLdaub4RB"
]

# Header
st.title("🍇 Date Fruit Classification System")
st.write("ANN-Based Machine Learning Prediction Application")

st.divider()

st.subheader("📂 Upload Date Fruit CSV")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("CSV uploaded successfully!")

    st.write("Dataset Preview")
    st.dataframe(df.head())

    if all(col in df.columns for col in feature_names):

        if st.button("🔍 Predict Date Fruit"):

            results = []

            with st.spinner("ANN Model is predicting..."):

                for _, row in df.iterrows():

                    features = [
                        float(row[col]) for col in feature_names
                    ]

                    response = requests.post(
                        API_URL,
                        json={"features": features}
                    )

                    if response.status_code == 200:
                        results.append(response.json())
                    else:
                        st.error(response.text)
                        st.stop()

            result_df = pd.DataFrame(results)

            st.subheader("🎯 Prediction Results")

            st.dataframe(
                pd.concat(
                    [df.reset_index(drop=True),
                     result_df.reset_index(drop=True)],
                    axis=1
                )
            )

            st.success("Prediction Completed!")

            csv = result_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Predictions",
                csv,
                "date_fruit_predictions.csv",
                "text/csv"
            )

    else:
        st.error(
            "CSV must contain all 34 required feature columns."
        )