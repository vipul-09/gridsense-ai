import shap
import pandas as pd

def shap_explain(model, row, feature_names):

    explainer = shap.Explainer(model)

    shap_values = explainer(row[feature_names])

    values = shap_values.values[0]

    importance = pd.DataFrame({
        "feature": feature_names,
        "impact": values
    })

    importance['abs_impact'] = importance['impact'].abs()

    importance = importance.sort_values(
        by='abs_impact',
        ascending=False
    )

    return importance


def shap_to_text(importance):

    feature_map = {

    # Forecast features
    "lag_1": "recent demand trend",
    "hour": "time of day",
    "day_of_week": "weekly consumption pattern",
    "is_weekend": "weekend usage behavior",

    # Anomaly features
    "rolling_mean_7": "historical average usage",
    "peer_dev": "neighborhood consumption deviation",
    "consumption": "current consumption level",
    "pct_drop": "sudden consumption drop"
}

    top_features = importance.head(3)

    explanations = []

    for _, row in top_features.iterrows():

        feature = row['feature']
        impact = row['impact']

        readable_name = feature_map.get(feature, feature)

        if impact > 0:
            explanations.append(
                f"{readable_name} increased anomaly likelihood"
            )
        else:
            explanations.append(
                f"{readable_name} reduced expected behavior"
            )

    return " | ".join(explanations)