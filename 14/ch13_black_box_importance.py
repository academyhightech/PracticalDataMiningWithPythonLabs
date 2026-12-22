# File: ch13_black_box_importance.py
# Global importance values of the black-box model are computed.
# These values carry no direction information; they show only relative impact.

import pandas as pd

from ch13_black_box_model import training_features, black_box_model

feature_importances = pd.Series(
    black_box_model.feature_importances_,
    index=training_features.columns
).sort_values(ascending=False)

for feature_name, importance in feature_importances.items():
    print(f"{feature_name}: {importance:.3f}")
