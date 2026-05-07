import sys
import os

# Add project root directory to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd

from src.data_gen import generate_data
from src.features import create_features
from src.anomaly import detect_anomalies
from src.model import forecast_zone
from src.explain import shap_explain, shap_to_text

# ----------------------------------
# CACHE
# ----------------------------------

@st.cache_data
def load_data():
    df, user_df = generate_data()
    df = create_features(df)
    return df, user_df


@st.cache_resource
def load_models(df):

    zone_df, model, features = forecast_zone(df)

    df, anomaly_model, anomaly_features = detect_anomalies(df)

    return (
        zone_df,
        model,
        features,
        df,
        anomaly_model,
        anomaly_features
    )

# ----------------------------------
# PAGE CONFIG
# ----------------------------------

st.set_page_config(
    page_title="GridSense AI",
    layout="wide"
)

# ----------------------------------
# LOAD DATA
# ----------------------------------

df, user_df = load_data()

(
    zone_df,
    model,
    features,
    df,
    anomaly_model,
    anomaly_features
) = load_models(df)

# ----------------------------------
# SIDEBAR
# ----------------------------------

st.sidebar.title("⚡ GridSense AI")

main_menu = st.sidebar.radio(
    "Navigation",
    ["Forecast", "Anomaly Detection"]
)

# ==================================
# FORECAST SECTION
# ==================================

if main_menu == "Forecast":

    st.title("📈 Demand Forecasting")

    forecast_menu = st.sidebar.selectbox(
        "Forecast Options",
        [
            "Demand Forecast",
            "Demand History",
            "Peak Risk"
        ]
    )

    # ----------------------------------
    # DEMAND FORECAST
    # ----------------------------------

    if forecast_menu == "Demand Forecast":

        st.subheader("🔮 Zone Demand Prediction")

        zone_choice = st.selectbox(
            "Select Zone",
            zone_df['zone'].unique()
        )

        zone_filtered = zone_df[
            zone_df['zone'] == zone_choice
        ]

        latest = zone_filtered.iloc[-1]

        prediction = latest['forecast']

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Demand",
            f"{prediction:.2f} MW"
        )

        if prediction > 2000:
            col2.error("⚠️ High Peak Risk")
        else:
            col2.success("✅ Demand Stable")

        st.line_chart(
            zone_filtered.set_index('timestamp')[
                ['consumption', 'forecast']
            ]
        )

        # SHAP
        st.subheader("🧠 SHAP Explainability")

        sample = zone_filtered.iloc[-1:]

        importance = shap_explain(
            model,
            sample[features],
            features
        )

        st.dataframe(importance)

        explanation = shap_to_text(importance)

        st.info(f"Explanation: {explanation}")

    # ----------------------------------
    # DEMAND HISTORY
    # ----------------------------------

    elif forecast_menu == "Demand History":

        st.subheader("📊 Historical Demand Trends")

        zone_choice = st.selectbox(
            "Select Zone",
            zone_df['zone'].unique(),
            key="history_zone"
        )

        history_df = zone_df[
            zone_df['zone'] == zone_choice
        ]

        st.line_chart(
            history_df.set_index('timestamp')['consumption']
        )

        avg_demand = history_df['consumption'].mean()

        max_demand = history_df['consumption'].max()

        col1, col2 = st.columns(2)

        col1.metric(
            "Average Demand",
            f"{avg_demand:.2f} MW"
        )

        col2.metric(
            "Peak Demand",
            f"{max_demand:.2f} MW"
        )

    # ----------------------------------
    # PEAK RISK
    # ----------------------------------

    elif forecast_menu == "Peak Risk":

        st.subheader("⚠️ Peak Risk Monitoring")

        # --------------------------------------
        # PEAK FORECAST TABLE
        # --------------------------------------

        peak_df = (
            zone_df
            .sort_values('forecast', ascending=False)
            .groupby('zone')
            .head(1)
            .copy()
        )

        peak_df = peak_df[
            [
                'zone',
                'timestamp',
                'forecast'
            ]
        ]

        peak_df.columns = [
            'Zone',
            'Expected Peak Time',
            'Peak Forecast (MW)'
        ]

        st.dataframe(peak_df)

        st.bar_chart(
            peak_df.set_index('Zone')[
                'Peak Forecast (MW)'
            ]
        )

        st.markdown("---")

        # --------------------------------------
        # DETAILED PEAK ANALYSIS
        # --------------------------------------

        st.markdown("## 🔍 Peak Risk Explainability")

        selected_zone = st.selectbox(
            "Select Zone for Analysis",
            zone_df['zone'].unique()
        )

        zone_peak = (
            zone_df[
                zone_df['zone'] == selected_zone
            ]
            .sort_values('forecast', ascending=False)
            .iloc[0:1]
        )

        peak_value = zone_peak['forecast'].iloc[0]
        peak_time = zone_peak['timestamp'].iloc[0]

        col1, col2 = st.columns(2)

        col1.metric(
            "Peak Forecast",
            f"{peak_value:.2f} MW"
        )

        col2.metric(
            "Expected Peak Time",
            str(peak_time)
        )

        # --------------------------------------
        # SHAP EXPLANATION
        # --------------------------------------

        st.markdown("### 🧠 SHAP Explainability")

        importance = shap_explain(
            model,
            zone_peak[features],
            features
        )

        st.dataframe(importance)

        explanation = shap_to_text(importance)

        st.info(explanation)

        # --------------------------------------
        # RISK LEVEL
        # --------------------------------------

        st.markdown("### ⚠️ Risk Assessment")

        if peak_value > 2200:

            st.error(
                "High peak demand risk detected. "
                "Immediate load balancing recommended."
            )

        elif peak_value > 2000:

            st.warning(
                "Moderate peak demand risk. "
                "Continue monitoring."
            )

        else:

            st.success(
                "Demand within acceptable range."
            )

# ==================================
# ANOMALY SECTION
# ==================================

elif main_menu == "Anomaly Detection":

    st.title("🚨 Anomaly Detection")

    anomaly_menu = st.sidebar.selectbox(
        "Anomaly Options",
        [
            "Detection",
            "History",
            "User Info"
        ]
    )

    anomalies = df[df['is_anomaly'] == True].copy()

    # ----------------------------------
    # DETECTION
    # ----------------------------------
    if anomaly_menu == "Detection":

        st.subheader("🚨 Active Anomalous Meters")

        if anomalies.empty:

            st.success("✅ No anomalies detected")

        else:

            # --------------------------------------
            # MERGE USER INFO
            # --------------------------------------

            merged = anomalies.merge(
                user_df,
                on='meter_id',
                how='left'
            )

            # --------------------------------------
            # UNIQUE ANOMALOUS METERS
            # --------------------------------------

            anomaly_meters = merged['meter_id'].unique()

            st.metric(
                "Active Anomalous Meters",
                len(anomaly_meters)
            )

            st.markdown("---")

            # --------------------------------------
            # EXPANDABLE METER CARDS
            # --------------------------------------

            for meter in anomaly_meters:

                meter_data = merged[
                    merged['meter_id'] == meter
                ].copy()

                latest = meter_data.iloc[-1]

                user_name = latest['user_name']
                address = latest['address']

                with st.expander(
                    f"🚨 {meter} | {user_name}"
                ):

                    st.write(f"### 👤 User Information")

                    st.write(f"**Name:** {user_name}")
                    st.write(f"**Address:** {address}")
                    st.write(f"**Zone:** {latest['zone']}")

                    st.markdown("---")

                    st.write("### 📈 Anomaly Timeline")

                    timeline = (
                        meter_data
                        .set_index('timestamp')['consumption']
                    )

                    st.line_chart(timeline)

                    st.markdown("---")

                    st.write("### 🚨 Anomaly Records")

                    # --------------------------------------
                    # SHAP REASON FUNCTION
                    # --------------------------------------

                    def generate_reason(row):

                        row_df = pd.DataFrame([row])

                        importance = shap_explain(
                            anomaly_model,
                            row_df,
                            anomaly_features
                        )

                        return shap_to_text(importance)

                    # --------------------------------------
                    # ACTION FUNCTION
                    # --------------------------------------

                    def recommend_action(row):

                        if row['pct_drop'] < -0.7:
                            return "Inspect meter for possible tampering"

                        elif abs(row['peer_dev']) > 70:
                            return "Monitor feeder and compare nearby meters"

                        else:
                            return "Continue observation"

                    meter_data['reason'] = meter_data.apply(
                        generate_reason,
                        axis=1
                    )

                    meter_data['recommended_action'] = meter_data.apply(
                        recommend_action,
                        axis=1
                    )

                    # --------------------------------------
                    # DISPLAY RECORDS
                    # --------------------------------------

                    for _, row in meter_data.iterrows():

                        st.markdown("---")

                        st.write(f"### 🕒 {row['timestamp']}")

                        st.write(
                            f"**Consumption:** "
                            f"{row['consumption']:.2f} kWh"
                        )

                        st.write("#### 🧠 SHAP Explanation")

                        st.info(row['reason'])

                        st.write("#### 🛠️ Recommended Action")

                        st.warning(row['recommended_action'])

                    # --------------------------------------
                    # PERSISTENCE ALERT
                    # --------------------------------------

                    if meter_data.shape[0] > 5:

                        st.error(
                            "⚠️ Sustained anomalous behavior detected"
                        )

                    else:

                        st.warning(
                            "⚠️ Temporary anomaly pattern observed"
                        )

    # ----------------------------------
    # HISTORY
    # ----------------------------------

    elif anomaly_menu == "History":

        st.subheader("📜 Anomaly History")

        if anomalies.empty:

            st.success("✅ No anomaly history available")

        else:

            # ======================================
            # ZONE COMPARISON
            # ======================================

            st.markdown("## 🗺️ Zone Comparison")

            zone_counts = (
                anomalies
                .groupby('zone')
                .size()
                .reset_index(name='anomaly_count')
            )

            st.bar_chart(
                zone_counts.set_index('zone')
            )

            st.dataframe(zone_counts)

            st.markdown("---")

            # ======================================
            # ZONE DETAILED HISTORY
            # ======================================

            st.markdown("## 📍 Zone Detailed History")

            selected_zone = st.selectbox(
                "Select Zone",
                anomalies['zone'].unique()
            )

            zone_history = anomalies[
                anomalies['zone'] == selected_zone
            ].copy()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Anomalies",
                zone_history.shape[0]
            )

            col2.metric(
                "Affected Meters",
                zone_history['meter_id'].nunique()
            )

            col3.metric(
                "Average Consumption",
                f"{zone_history['consumption'].mean():.2f} kWh"
            )

            st.markdown("---")

            st.markdown("### 📈 Zone Anomaly Timeline")

            timeline = (
                zone_history
                .groupby('timestamp')['consumption']
                .mean()
            )

            st.line_chart(timeline)

            st.markdown("---")

            # --------------------------------------
            # SHAP REASON FUNCTION
            # --------------------------------------

            def generate_reason(row):

                row_df = pd.DataFrame([row])

                importance = shap_explain(
                    anomaly_model,
                    row_df,
                    anomaly_features
                )

                return shap_to_text(importance)

            # --------------------------------------
            # ACTION FUNCTION
            # --------------------------------------

            def recommend_action(row):

                if row['pct_drop'] < -0.7:
                    return "Inspect meter for possible tampering"

                elif abs(row['peer_dev']) > 70:
                    return "Monitor feeder and compare nearby meters"

                else:
                    return "Continue observation"

            # --------------------------------------
            # GENERATE REASONS
            # --------------------------------------

            zone_history['reason'] = zone_history.apply(
                generate_reason,
                axis=1
            )

            zone_history['recommended_action'] = zone_history.apply(
                recommend_action,
                axis=1
            )

            zone_history['consumption'] = (
                zone_history['consumption']
                .round(2)
                .astype(str) + " kWh"
            )

            display_cols = [
                'timestamp',
                'meter_id',
                'consumption',
                'reason',
                'recommended_action'
            ]

            zone_history_sorted = (
                zone_history[display_cols]
                .sort_values(by='timestamp', ascending=False)
            )

            with st.expander(
               f"🚨 View All Anomaly Records for {selected_zone}"
            ):

             for _, row in zone_history_sorted.iterrows():

                  st.markdown("---")

                  st.write(f"### 🕒 {row['timestamp']}")

                  st.write(f"**Meter ID:** {row['meter_id']}")
                  st.write(f"**Consumption:** {row['consumption']}")

                  st.write("#### 🧠 SHAP Explanation")
                  st.info(row['reason'])

                  st.write("#### 🛠️ Recommended Action")
                  st.warning(row['recommended_action'])

            st.markdown("---")

            # ======================================
            # METER DETAILED HISTORY
            # ======================================

            st.markdown("## ⚡ Meter-wise Detailed History")

            selected_meter = st.selectbox(
                "Select Meter",
                anomalies['meter_id'].unique()
            )

            meter_history = anomalies[
                anomalies['meter_id'] == selected_meter
            ].copy()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Meter Anomalies",
                meter_history.shape[0]
            )

            col2.metric(
                "Zone",
                meter_history['zone'].iloc[0]
            )

            col3.metric(
                "Average Consumption",
                f"{meter_history['consumption'].mean():.2f} kWh"
            )

            st.markdown("---")

            st.markdown("### 📈 Meter Anomaly Timeline")

            st.line_chart(
                meter_history.set_index('timestamp')['consumption']
            )

            st.markdown("---")

            meter_history['reason'] = meter_history.apply(
                generate_reason,
                axis=1
            )

            meter_history['recommended_action'] = meter_history.apply(
                recommend_action,
                axis=1
            )

            meter_history['consumption'] = (
                meter_history['consumption']
                .round(2)
                .astype(str) + " kWh"
            )

            meter_display_cols = [
                'timestamp',
                'meter_id',
                'zone',
                'consumption',
                'reason',
                'recommended_action'
            ]

            meter_history_sorted = (
                meter_history[meter_display_cols]
                .sort_values(by='timestamp', ascending=False)
            )

            with st.expander(
               f"🚨 View Detailed Anomaly Records for {selected_meter}"
          ):

             for _, row in meter_history_sorted.iterrows():

               st.markdown("---")

               st.write(f"### 🕒 {row['timestamp']}")

               st.write(f"**Zone:** {row['zone']}")
               st.write(f"**Consumption:** {row['consumption']}")

               st.write("#### 🧠 SHAP Explanation")
               st.info(row['reason'])

               st.write("#### 🛠️ Recommended Action")
               st.warning(row['recommended_action'])

            if meter_history.shape[0] > 5:

                st.error(
                    "⚠️ Sustained anomalous behavior detected across multiple intervals"
                )

            else:

                st.warning(
                    "⚠️ Limited anomaly activity detected"
                )

    # ----------------------------------
    # USER INFO
    # ----------------------------------

    elif anomaly_menu == "User Info":

        st.subheader("👤 User & Meter Information")

        selected_zone = st.selectbox(
            "Select Zone",
            user_df['address']
            .str.split(',')
            .str[0]
            .unique()
        )

        # --------------------------------------
        # FILTER OPTION
        # --------------------------------------

        status_filter = st.selectbox(
            "Filter Meter Status",
            [
             "All Meters",
             "Only Anomalous",
             "Only Normal"
         ]
    )

        # --------------------------------------
        # FILTER USERS BY ZONE
        # --------------------------------------

        zone_users = user_df[
           user_df['address'].str.contains(selected_zone)
        ].copy()

        anomaly_meters = df[
            df['is_anomaly'] == True
        ]['meter_id'].unique()

        zone_users['status'] = zone_users['meter_id'].apply(
    lambda x: "⚠️ Anomaly Detected" if x in anomaly_meters else "✅ Normal"
     )
        # --------------------------------------
# APPLY STATUS FILTER
# --------------------------------------

        if status_filter == "Only Anomalous":

           zone_users = zone_users[
           zone_users['status'] == "⚠️ Anomaly Detected"
       ]

        elif status_filter == "Only Normal":

         zone_users = zone_users[
         zone_users['status'] == "✅ Normal"
       ]

        latest_consumption = (
            df.sort_values('timestamp')
            .groupby('meter_id')
            .tail(1)[['meter_id', 'consumption']]
        )

        zone_users = zone_users.merge(
            latest_consumption,
            on='meter_id',
            how='left'
        )

        zone_users['consumption'] = (
            zone_users['consumption']
            .round(2)
            .astype(str) + " kWh"
        )

        zone_users.columns = [
            "Meter ID",
            "User Name",
            "Address",
            "Status",
            "Latest Consumption"
        ]

        st.dataframe(zone_users)

# ==================================
# FOOTER
# ==================================

st.markdown('---')

st.success(
    'GridSense AI System Operational ✅'
)