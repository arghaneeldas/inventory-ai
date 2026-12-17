import numpy as np
import pandas as pd
from src.linear_risk import FEATURES, train, score, levels


def test_training_cutoff_and_missing_values():
    data = pd.DataFrame({key: [0., 1., np.nan, 2.] for key in FEATURES})
    data["d_num"] = [1100, 1513, 1514, 1521]
    data["stockout_next_7"] = [1, 0, 1, 1]
    np.testing.assert_allclose(score(train(data), data), [1, 0, .5, 0], atol=1e-8)


def test_alert_bands():
    assert levels(np.array([0., .125, .25, .375]), .25).tolist() == [
        "LOW", "MEDIUM", "HIGH", "CRITICAL"
    ]
