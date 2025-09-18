import streamlit as st
import pickle
import numpy as np

# Load model
with open("wine_quality_pred.pkl", "rb") as f:
    model = pickle.load(f)

st.header("🍷 Wine Quality Prediction")
st.subheader("Adjust the sliders and click Predict")

volatile_acidity = st.slider("Volatile Acidity", 0.0, 2.0, step=0.01)
citric_acid     = st.slider("Citric Acid",     0.0, 2.0, step=0.01)
sulphates       = st.slider("Sulphates",       0.0, 2.0, step=0.01)
alcohol         = st.slider("Alcohol",         0.0,15.0, step=0.1)

input_data = np.array([[volatile_acidity, citric_acid, sulphates, alcohol]])

if st.button("Predict"):
    result = model.predict(input_data)
    if result[0] == 1:
        st.success("Wine quality is GOOD 🍇")
    else:
        st.error("Wine quality is BAD 🍷")
