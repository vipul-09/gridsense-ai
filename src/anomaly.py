from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

def detect_anomalies(df):

    # -----------------------------------
    # RULE-BASED FEATURES
    # -----------------------------------

    df['pct_drop'] = (
        (df['consumption'] - df['rolling_mean_7'])
        / df['rolling_mean_7']
    )

    rule_flag = df['pct_drop'] < -0.6

    # -----------------------------------
    # PEER COMPARISON
    # -----------------------------------

    peer_mean = (
        df.groupby(['zone', 'timestamp'])['consumption']
        .transform('mean')
    )

    df['peer_dev'] = df['consumption'] - peer_mean

    peer_flag = abs(df['peer_dev']) > 50

    # -----------------------------------
    # ISOLATION FOREST
    # -----------------------------------

    features = [
        'consumption',
        'lag_1',
        'rolling_mean_7'
    ]

    iso = IsolationForest(contamination=0.02)

    df['ml_flag'] = iso.fit_predict(df[features])

    # -----------------------------------
    # FINAL ANOMALY LABEL
    # -----------------------------------

    df['anomaly_score'] = (
        rule_flag.astype(int)
        + peer_flag.astype(int)
        + (df['ml_flag'] == -1).astype(int)
    )

    df['is_anomaly'] = df['anomaly_score'] >= 2

    # -----------------------------------
    # TRAIN XGBOOST FOR SHAP
    # -----------------------------------

    shap_features = [
        'consumption',
        'lag_1',
        'rolling_mean_7',
        'pct_drop',
        'peer_dev'
    ]

    X = df[shap_features]
    y = df['is_anomaly'].astype(int)

    model = XGBClassifier(
        n_estimators=50,
        max_depth=3
    )

    model.fit(X, y)

    return df, model, shap_features