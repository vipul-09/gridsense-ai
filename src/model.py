from xgboost import XGBRegressor

def forecast_zone(df):
    zone_df = df.groupby(['timestamp','zone'])['consumption'].sum().reset_index()

    zone_df['hour'] = zone_df['timestamp'].dt.hour
    zone_df['day_of_week'] = zone_df['timestamp'].dt.dayofweek
    zone_df['is_weekend'] = zone_df['day_of_week'] >= 5

    zone_df['lag_1'] = zone_df.groupby('zone')['consumption'].shift(1)

    zone_df = zone_df.dropna()

    features = ['hour','lag_1','day_of_week','is_weekend']
    X = zone_df[features]
    y = zone_df['consumption']

    model = XGBRegressor(n_estimators=100, max_depth=4)
    model.fit(X, y)

    zone_df['forecast'] = model.predict(X)

    return zone_df, model, features