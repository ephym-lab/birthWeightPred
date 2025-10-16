import os
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Birth Weight Predictor", layout="centered")
st.title("🍼 Birth Weight Prediction App")

# Required features for prediction (columns expected by your model)
FEATURES = [
    'gestitation in weeks',
    'sex',
    'gravidae',
    'chlorhexidine on cord',
    'delivery complication',
    'mode of delivery'
]

# Widget configuration: choose 'number' or 'select' with options for each feature.
# Adjust the options to match how your model was trained if needed.
WIDGETS = {
    'gestitation in weeks': ('number', {'min_value': 20, 'max_value': 45, 'value': 39, 'step': 1}),
    'sex': ('select', ['Male', 'Female']),
    'gravidae': ('number', {'min_value': 0, 'max_value': 20, 'value': 1, 'step': 1}),
    'chlorhexidine on cord': ('select', ['Yes', 'No']),
    'delivery complication': ('select', ['Yes', 'No']),
    'mode of delivery': ('select', ['Vaginal', 'Cesarean', 'Instrumental'])
}

st.subheader("🧮 Enter Values for Prediction")

# Collect inputs
user_input = {}
for feature in FEATURES:
    widget = WIDGETS.get(feature)
    if widget is None:
        # fallback to text input if not configured
        user_input[feature] = st.text_input(feature)
        continue

    kind = widget[0]
    if kind == 'number':
        params = widget[1]
        # number_input expects named args; provide defaults if missing
        minv = params.get('min_value', None)
        maxv = params.get('max_value', None)
        val = params.get('value', 0.0)
        step = params.get('step', None)
        if step is not None:
            user_input[feature] = st.number_input(feature, min_value=minv, max_value=maxv, value=val, step=step)
        else:
            user_input[feature] = st.number_input(feature, min_value=minv, max_value=maxv, value=val)
    elif kind == 'select':
        options = widget[1]
        user_input[feature] = st.selectbox(feature, options)
    else:
        user_input[feature] = st.text_input(feature)

# Load model from a fixed path in the app directory
MODEL_PATH = "model.pkl"

if not os.path.exists(MODEL_PATH):
    st.info(f"👈 Place your trained model at '{MODEL_PATH}' (joblib .pkl) and reload the app.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

if st.button("Predict Birth Weight"):
    # Create DataFrame with a single row for prediction. Column names must match what the model expects.
    input_df = pd.DataFrame([user_input], columns=FEATURES)
    try:
        prediction = model.predict(input_df)[0]
        st.success(f"🎯 Predicted Birth Weight: {float(prediction):.2f} kg")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
