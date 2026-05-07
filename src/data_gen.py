import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_data():
    np.random.seed(42)

    zones = [
        "Indiranagar",
        "Whitefield",
        "Yelahanka"
    ]

    timestamps = pd.date_range(
        datetime.now() - timedelta(days=3),
        periods=3 * 24 * 4,
        freq="15min"
    )

    rows = []
    users = []

    meter_id_counter = 1000

    for zone in zones:

        for _ in range(10):

            meter_id = f"M{meter_id_counter}"
            meter_id_counter += 1

            # Base demand (MW-like synthetic scale)
            base = np.random.uniform(80, 250)

            for t in timestamps:

                hour = t.hour

                # Morning + evening peak behavior
                demand = base

                # Daily usage pattern
                demand += 40 * np.sin((hour - 6) / 24 * 2 * np.pi)

                # Evening peak boost
                if 18 <= hour <= 21:
                    demand += 60

                # Night dip
                if 1 <= hour <= 5:
                    demand -= 30

                # Random variation
                demand += np.random.normal(0, 5)

                # Prevent negative values
                demand = max(demand, 5)

                rows.append([
                    t,
                    meter_id,
                    zone,
                    round(demand, 2)
                ])

            # User metadata
            users.append([
                meter_id,
                f"User_{meter_id}",
                f"{zone}, Bangalore"
            ])

    # Main dataframe
    df = pd.DataFrame(
        rows,
        columns=[
            "timestamp",
            "meter_id",
            "zone",
            "consumption"
        ]
    )

    # User info dataframe
    user_df = pd.DataFrame(
        users,
        columns=[
            "meter_id",
            "user_name",
            "address"
        ]
    )

    # -------------------------
    # Inject sustained anomalies
    # -------------------------

    anomaly_meters = df['meter_id'].sample(5)

    for meter in anomaly_meters:

        meter_indices = df[df['meter_id'] == meter].index

        # Choose continuous anomaly window
        start_idx = np.random.randint(0, len(meter_indices) - 8)

        anomaly_idx = meter_indices[start_idx:start_idx + 8]

        # Sudden sustained drop
        df.loc[anomaly_idx, 'consumption'] *= 0.2

    return df, user_df