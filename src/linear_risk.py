"""Linear probability model for a simulated stock-out within seven days."""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

FEATURES = [
    "on_hand", "pending_quantity", "rolling_demand_mean_7",
    "rolling_demand_std_7", "rolling_demand_mean_28", "lead_time_mean",
    "supplier_delay_risk", "days_of_cover", "ROP",
]


def train(frame):
    # Leave seven days between training origins and validation origins.
    rows = frame.loc[frame.d_num.between(1100, 1513)]
    return make_pipeline(SimpleImputer(strategy="median"), LinearRegression()).fit(rows[FEATURES].astype(float), rows.stockout_next_7)


def score(model, frame):
    return np.clip(model.predict(frame[FEATURES].astype(float)), 0, 1)


def levels(scores, threshold):
    """High starts at the validation cutoff. Critical starts 50% above it."""
    return np.select(
        [scores >= min(1., 1.5 * threshold), scores >= threshold,
         scores >= threshold / 2],
        ["CRITICAL", "HIGH", "MEDIUM"], default="LOW",
    )
