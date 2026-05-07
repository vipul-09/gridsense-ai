def create_features(df):
    df = df.sort_values(['meter_id','timestamp'])

    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'] >= 5

    df['lag_1'] = df.groupby('meter_id')['consumption'].shift(1)
    df['lag_24'] = df.groupby('meter_id')['consumption'].shift(96)

    df['rolling_mean_7'] = df.groupby('meter_id')['consumption'].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )

    return df.dropna()