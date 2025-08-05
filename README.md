<div align="center">
  <img src="https://img.icons8.com/emoji/96/motorway-emoji.png" width="80" />
  <h1>Real-time traffic forecasting using machine learning models for intelligent urban planning</h1>

  <a href="https://github.com/sowmyapavani03/TRAFFIC-PREDICTION"><img src="https://img.shields.io/github/stars/sowmyapavani03/TRAFFIC-PREDICTION?style=social"/></a>
  <a href="https://github.com/sowmyapavani03/TRAFFIC-PREDICTION"><img src="https://img.shields.io/github/forks/sowmyapavani03/TRAFFIC-PREDICTION?style=social"/></a>
</div>

---

## 🧭 Table of Contents

- [📌 Overview](#-overview)
- [🚀 Features](#-features)
- [🧰 Tech Stack](#-tech-stack)
- [📂 Project Structure](#-project-structure)
- [🧠 Methodology](#-methodology)
- [📸 Sample Output](#-sample-output)
- [💻 Getting Started](#-getting-started)
- [🚧 Future Enhancements](#-future-enhancements)
- [👨‍💻 Author](#-author)
- [📄 License](#-license)

---

## 📌 Overview

This project aims to predict traffic volume using supervised machine learning techniques. Leveraging features such as time, weather, and holidays, the model enables cities to better manage congestion and optimize traffic signals.

---

## 🚀 Features

- 🧠 Trained on real-world traffic data  
- 🌦 Integrates temporal, weather, and calendar data  
- 📊 Predicts vehicle volume per hour  
- 📉 Evaluates with RMSE & R² Score  
- 🧪 Visualizes predicted vs actual performance  

---

## 🧰 Tech Stack

| Component      | Tool                                                                 |
|----------------|----------------------------------------------------------------------|
| Language       | ![Python](https://img.icons8.com/color/24/python.png) Python 3.10+   |
| ML Framework   | ![Sklearn](https://img.icons8.com/external-tal-revivo-color-tal-revivo/24/scikit-learn.png) Scikit-learn |
| Data Handling  | ![Pandas](https://img.icons8.com/color/24/pandas.png) Pandas, ![NumPy](https://img.icons8.com/color/24/numpy.png) NumPy |
| Visualization  | ![Matplotlib](https://img.icons8.com/color/24/plotly.png) Matplotlib, Seaborn |
| Notebook       | ![Jupyter](https://img.icons8.com/external-flatart-icons-outline-flatarticons/24/jupyter.png) Jupyter Notebook |

---

## 📂 Project Structure

```
TRAFFIC-PREDICTION/
├── Traffic Prediction.ipynb       # End-to-end implementation
├── traffic_data.csv               # Dataset used for training & testing
├── assets/                        # Visuals and output screenshots
└── README.md                      # Documentation
```

---

## 🧠 Methodology

### 📥 Input Features

- `date_time`: Timestamp of record  
- `temperature`: Ambient temperature in Celsius  
- `weather`: Weather condition (rain, snow, etc.)  
- `holiday`: Indicator for public holidays  
- `traffic_volume`: Target variable (vehicles/hour)  

### 🔧 Data Preprocessing

- Datetime feature extraction (hour, day, weekday)  
- Encoding categorical variables  
- Normalization of numeric values  
- Handling missing data (if any)  

### 🤖 Model Training

- **Linear Regression**  
- **Decision Tree Regressor**  
- **Random Forest Regressor** ✅ Best performer  

### 📏 Evaluation Metrics

| Metric        | Value     |
|---------------|-----------|
| RMSE          | ~430.25   |
| R² Score      | ~0.92     |

---

## 📸 Sample Output

```plaintext
Predicted vs Actual Traffic Volume
```

<img src="https://raw.githubusercontent.com/sowmyapavani03/TRAFFIC-PREDICTION/main/assets/traffic-forecast-sample.png" width="85%" />

---

## 💻 Getting Started

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/sowmyapavani03/TRAFFIC-PREDICTION.git
cd TRAFFIC-PREDICTION
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Run the Notebook
```bash
jupyter notebook "Traffic Prediction.ipynb"
```

---

## 🚧 Future Enhancements

- ⏱ Real-time predictions via GPS or IoT  
- 🧠 Use of LSTM for time-series modeling  
- 🗺️ Heatmaps or geo-mapped visuals  
- 📊 Deployment via Streamlit/Flask  

---

## 👨‍💻 Author

**Sowmya Pavani Bandi**  
🔗 [GitHub Profile](https://github.com/sowmyapavani03)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

> 🚘 "Smarter mobility begins with accurate predictions."
