import streamlit as st
import numpy as np
import pandas as pd
import xgboost as xgb
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

# Load models
traffic_model = xgb.XGBClassifier()
traffic_model.load_model("xgboost_traffic_model.json")
suggestion_model = tf.keras.models.load_model("cnn_lstm_suggestion_model.h5")

# Load encoders and scaler
label_encoders = joblib.load("label_encoders.pkl")
scaler = joblib.load("scaler.pkl")
traffic_status_le = joblib.load("traffic_status_le.pkl")
suggestion_le = joblib.load("suggestion_le.pkl")
street_le = joblib.load("street_le.pkl")

# Define features
features = ['Vehicle_Type', 'Source', 'Destination', 'Week_Day', 'Time_Band', 'Weather_Condition',
            'Traffic_Time_Minutes', 'Alternate_Route_Time_Minutes', 'Severity']

# Streamlit UI
st.title("🚦 Traffic Prediction System")

# Input fields
input_data = {}
for feature in features:
    input_data[feature] = st.text_input(f"Enter {feature}")

if st.button("Predict Traffic"):
    try:
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])
        for col in features:
            input_df[col] = label_encoders[col].transform(input_df[col])
        input_df[features] = scaler.transform(input_df[features])
        
        # Predict Traffic Status
        traffic_pred = traffic_model.predict(input_df[features].values)
        traffic_status = traffic_status_le.inverse_transform(traffic_pred)[0]
        
        # Prepare LSTM Input
        input_lstm = input_df[features].values.reshape((1, len(features), 1))
        suggestion_pred, street_pred = suggestion_model.predict(input_lstm)
        suggestion_label = np.argmax(suggestion_pred, axis=1)[0]
        street_label = np.argmax(street_pred, axis=1)[0]
        suggestion = suggestion_le.inverse_transform([suggestion_label])[0]
        street = street_le.inverse_transform([street_label])[0]
        
        # Display Results
        st.success(f"🚦 Traffic Status: {traffic_status}")
        st.info(f"📢 Suggested Route: {suggestion}")
        st.warning(f"🛣️ Suggested Street: {street}")
    except Exception as e:
        st.error(f"Error: {e}")

