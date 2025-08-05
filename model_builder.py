import numpy as np
import pandas as pd
import xgboost as xgb
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical

# Load data
data = pd.read_csv("traffic_data.csv")

# Select key features for traffic prediction
features = ['Vehicle_Type', 'Source', 'Destination', 'Week_Day', 'Time_Band', 'Weather_Condition',
            'Traffic_Time_Minutes', 'Alternate_Route_Time_Minutes', 'Severity']
target_traffic_status = 'Traffic_Status'
target_suggestion = ['Suggestion', 'Street']

# Encode categorical features
label_encoders = {}
for col in features:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# Encode target variables
traffic_status_le = LabelEncoder()
data[target_traffic_status] = traffic_status_le.fit_transform(data[target_traffic_status])
suggestion_le = LabelEncoder()
street_le = LabelEncoder()
data['Suggestion'] = suggestion_le.fit_transform(data['Suggestion'])
data['Street'] = street_le.fit_transform(data['Street'])

# Scale features
scaler = StandardScaler()
data[features] = scaler.fit_transform(data[features])

# Prepare input and output data
X = data[features].values
y_traffic = data[target_traffic_status].values  # For XGBoost
y_suggestion = to_categorical(data['Suggestion'].values)
y_street = to_categorical(data['Street'].values)  # For CNN + LSTM

# Train-test split
X_train, X_test, y_traffic_train, y_traffic_test, y_suggestion_train, y_suggestion_test, y_street_train, y_street_test = train_test_split(
    X, y_traffic, y_suggestion, y_street, test_size=0.2, random_state=42
)

# 🚀 XGBoost Model 🚀
traffic_model = xgb.XGBClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=7,
    subsample=0.8, colsample_bytree=0.8
)
traffic_model.fit(X_train, y_traffic_train)

# 📌 CNN + LSTM Model Enhancements 📌
X_train_lstm = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test_lstm = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# Define input shape
input_layer = Input(shape=(X_train_lstm.shape[1], 1))

# CNN + LSTM Model
x = Conv1D(64, kernel_size=5, activation='relu', padding='same')(input_layer)
x = BatchNormalization()(x)
x = Conv1D(128, kernel_size=3, activation='relu', padding='same')(x)
x = LSTM(128, return_sequences=True)(x)
x = LSTM(64)(x)
x = Dropout(0.4)(x)
x = Dense(128, activation='relu')(x)
suggestion_output = Dense(y_suggestion.shape[1], activation='softmax', name='suggestion_output')(x)
street_output = Dense(y_street.shape[1], activation='softmax', name='street_output')(x)

# Build CNN + LSTM Model
suggestion_model = Model(inputs=input_layer, outputs=[suggestion_output, street_output])

# Compile Model
suggestion_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                         loss=['categorical_crossentropy', 'categorical_crossentropy'],
                         metrics=[['accuracy'], ['accuracy']])

# Train CNN + LSTM Model
suggestion_model.fit(X_train_lstm, [y_suggestion_train, y_street_train],
                     validation_data=(X_test_lstm, [y_suggestion_test, y_street_test]),
                     epochs=15, batch_size=16)

# Evaluate Models
traffic_acc = traffic_model.score(X_test, y_traffic_test) * 100
suggestion_scores = suggestion_model.evaluate(X_test_lstm, [y_suggestion_test, y_street_test])

print(f"🚦 Traffic Status Prediction Accuracy: {traffic_acc:.2f}%")
print(f"📢 Suggestion Prediction Accuracy: {suggestion_scores[1] * 100:.2f}%")
print(f"🛣️ Street Prediction Accuracy: {suggestion_scores[2] * 100:.2f}%")

# Save Models
traffic_model.save_model("xgboost_traffic_model.json")
suggestion_model.save("cnn_lstm_suggestion_model.h5")

print("✅ Models saved successfully!")

import joblib

# Save label encoders, scalers, and models
joblib.dump(label_encoders, "label_encoders.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(traffic_status_le, "traffic_status_le.pkl")
joblib.dump(suggestion_le, "suggestion_le.pkl")
joblib.dump(street_le, "street_le.pkl")

print("✅ Encoders and scalers saved successfully!")


def predict_traffic_status(input_data):
    # Preprocess input data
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
    
    return {
        "Traffic Status": traffic_status,
        "Suggestion": suggestion,
        "Street": street
    }

# Example Prediction
example_input = {
    "Vehicle_Type": "Car",
    "Source": "Lajpat Nagar",
    "Destination": "Saket",
    "Week_Day": "Monday",
    "Time_Band": "Morning",
    "Weather_Condition": "Clear",
    "Traffic_Time_Minutes": 40,
    "Alternate_Route_Time_Minutes": 47,
    "Severity": 2
}

result = predict_traffic_status(example_input)
print("🔍 Prediction Result:", result)
