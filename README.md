# ⚡ GridSense AI

Explainable AI system for smart-grid demand forecasting and sustained anomaly detection using XGBoost, SHAP, and Streamlit.

---

# 📌 Problem Statement

Modern power utilities face major challenges such as:

- Sudden demand spikes
- Transformer overloading
- Smart meter failures
- Electricity theft
- Persistent abnormal consumption behavior

Traditional monitoring systems are mostly reactive and often generate excessive false alarms.

GridSense AI provides an intelligent and explainable monitoring platform that helps utilities proactively forecast demand and identify sustained anomalies in real time.

---

# 🚀 Features

## 📈 Demand Forecasting
- Zone-level electricity demand prediction
- Peak demand monitoring
- Historical demand analysis
- XGBoost-based forecasting

---

## 🚨 Sustained Anomaly Detection
- Smart meter anomaly detection
- Persistent abnormal behavior analysis
- Peer comparison
- Isolation Forest + XGBoost scoring
- Rule-based anomaly signals

---

## 🧠 Explainable AI
- SHAP-based explainability
- Human-readable prediction reasoning
- Feature contribution analysis
- Transparent anomaly explanations

---

## 👤 User & Meter Monitoring
- Meter-wise anomaly tracking
- Zone-wise anomaly history
- User information and address mapping
- Risk-based filtering

---

# 🏗️ Prototype System Architecture

```text
                    Synthetic Smart Meter Data
                     (15-minute interval data)
        ------------------------------------------------
        | Timestamp | Meter ID | Zone | User Info |
        | Address | Consumption (kWh) | Peak Patterns |
        ------------------------------------------------
                                   │
                                   ▼

                     Data Ingestion Layer
              (load synthetic smart meter streams)
                                   │
                                   ▼

                  Preprocessing & Cleaning
      ------------------------------------------------
      • Handle missing values
      • Smooth noisy consumption readings
      • Normalize consumption patterns
      • Time-series formatting
      ------------------------------------------------
                                   │
                                   ▼

            Feature Engineering (Tabular Conversion)
      ------------------------------------------------
      • Recent demand trend (lag features)
      • Historical rolling averages
      • Time of day
      • Weekly usage behavior
      • Weekend indicators
      • Neighborhood consumption deviation
      ------------------------------------------------
                                   │
                 ┌─────────────────┴─────────────────┐
                 ▼                                   ▼

        Demand Forecasting                  Anomaly Detection
          (XGBoost Model)          (Rules + Isolation Forest +
                                            XGBoost Scoring)
                 │                                   │
                 ▼                                   ▼

      Peak Demand Prediction          Sustained Anomaly Detection
      • Future demand (MW)            • Sudden usage drops
      • Peak load estimation          • Peer deviation
      • Zone risk assessment          • Persistent abnormal behavior

                 └─────────────────┬─────────────────┘
                                   ▼

                     SHAP Explainability Layer
      ------------------------------------------------
      • Feature contribution analysis
      • Explain prediction reasoning
      • Human-readable explanations
      ------------------------------------------------
                                   │
                                   ▼

                        Decision Engine
      ------------------------------------------------
      • Combine anomaly signals
      • Confidence scoring
      • Risk prioritization
      • Recommended actions
      ------------------------------------------------
                                   │
                                   ▼

                        Streamlit Dashboard UI
      ------------------------------------------------
      • Demand Forecasting
      • Demand History
      • Peak Risk Monitoring
      • Anomaly Detection
      • Zone & Meter History
      • User & Meter Information
      • SHAP Explainability
      ------------------------------------------------
```

---

# 🛠️ Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP

---

# 🧠 Machine Learning Workflow

## 1. Time-Series to Tabular Conversion

The smart meter time-series data is transformed into tabular machine learning features such as:

- Recent demand trend
- Rolling averages
- Time-of-day features
- Weekly consumption behavior
- Neighborhood deviation

This enables efficient learning using XGBoost.

---

## 2. Demand Forecasting

GridSense AI uses XGBoost Regression to:
- forecast electricity demand,
- predict future peak loads,
- and identify high-risk demand zones.

---

## 3. Anomaly Detection

The anomaly engine combines:
- Rule-based detection
- Peer comparison
- Isolation Forest
- XGBoost anomaly scoring

Only sustained abnormal behavior is flagged to reduce false positives.

---

## 4. SHAP Explainability

SHAP is used to:
- explain predictions,
- identify influential features,
- and generate human-readable reasoning for utility operators.

Example explanations:
- Recent demand trend strongly influenced prediction
- Neighborhood consumption deviation increased anomaly likelihood
- Time-of-day behavior contributed to peak demand

---

# 📊 Dashboard Modules

## 📈 Forecast
- Demand Forecast
- Demand History
- Peak Risk Monitoring

---

## 🚨 Anomaly Detection
- Active Anomalous Meters
- Zone-wise History
- Meter-wise History
- SHAP Explanations
- Recommended Actions

---

## 👤 User Information
- Zone filtering
- Meter status filtering
- User details and address mapping

---

# ▶️ How to Run

## 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/gridsense-ai.git
cd gridsense-ai
```

---

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Run Application

```bash
streamlit run app/streamlit_app.py
```

---

# 📁 Project Structure

```text
gridsense-ai/
│
├── app/
│   └── streamlit_app.py
│
├── src/
│   ├── anomaly.py
│   ├── data_gen.py
│   ├── explain.py
│   ├── features.py
│   ├── model.py
│   └── __init__.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🔬 Prototype Dataset

For the prototype phase, realistic synthetic smart-meter data is generated to simulate:
- daily consumption patterns,
- peak-hour behavior,
- sustained anomalies,
- and user-level grid activity.

This approach avoids privacy issues associated with real utility datasets.

---

# 🎯 Future Improvements

- Real-time IoT smart meter integration
- Weather-aware forecasting
- Transformer-level analytics
- Mobile alerts and notifications
- Utility API integration
- GIS-based grid visualization

---

# 👨‍💻 Developed For

Hackathon prototype focused on:
- Explainable AI
- Smart-grid analytics
- Demand forecasting
- Persistent anomaly detection
- Utility decision support systems

---

# ✅ System Status

GridSense AI System Operational