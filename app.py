import streamlit as st
import pickle
import numpy as np
import os


# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="Loan Prediction",
    page_icon="🏦",
    layout="wide"
)


# -------------------------
# Check Files
# -------------------------
if not os.path.exists("model.pkl"):
    st.error("model.pkl file not found")
    st.stop()


if not os.path.exists("scaler.pkl"):
    st.error("scaler.pkl file not found")
    st.stop()


# -------------------------
# Load Files
# -------------------------
with open(
    "model.pkl",
    "rb"
) as file:

    model = pickle.load(
        file
    )


with open(
    "scaler.pkl",
    "rb"
) as file:

    scaler = pickle.load(
        file
    )


# -------------------------
# Title
# -------------------------
st.title(
    "🏦 Loan Approval Prediction"
)

st.write(
    "Predict whether a loan will be approved."
)


# -------------------------
# Inputs
# -------------------------
col1, col2 = st.columns(2)


with col1:

    income = st.number_input(
        "Applicant Income",
        value=5000
    )

    co_income = st.number_input(
        "Coapplicant Income",
        value=2000
    )


with col2:

    loan = st.number_input(
        "Loan Amount",
        value=150
    )

    credit = st.selectbox(
        "Credit History",
        [0, 1]
    )


# -------------------------
# Prediction
# -------------------------
if st.button(
    "Predict"
):

    input_data = np.zeros(
        (1, 11)
    )


    input_data[0][5] = income
    input_data[0][6] = co_income
    input_data[0][7] = loan
    input_data[0][9] = credit


    input_data = scaler.transform(
        input_data
    )


    prediction = model.predict(
        input_data
    )


    st.markdown("---")


    if prediction[0] == 1:

        st.success(
            "✅ Loan Approved"
        )

    else:

        st.error(
            "❌ Loan Rejected"
        )