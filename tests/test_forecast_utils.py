import unittest

import pandas as pd
import patsy

from forecast_utils import (
    MODEL_FORMULA,
    adjust_summer_temperature,
    predict_2026_preliminary
)


class ConstantModel:

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, predictors):
        return self.predictions[:len(predictors)]


class ForecastCategoryTests(unittest.TestCase):

    def test_price_increase_and_negative_predictions(self):
        training = pd.DataFrame({
            "total_sales": [10.0, 20.0],
            "day_of_week": ["Monday", "Tuesday"],
            "month": [4, 5],
            "holiday": ["None", "None"],
            "event": ["None", "None"],
            "brock_session": [0, 0],
            "promo": [0, 0],
            "temp_high_c": [10.0, 12.0],
            "precip_mm": [0.0, 1.0],
            "time_trend": [1, 2]
        })
        _, training_design = patsy.dmatrices(
            MODEL_FORMULA,
            training,
            return_type="dataframe"
        )
        future = pd.DataFrame({
            "date": pd.to_datetime(
                ["2026-03-31", "2026-04-01", "2026-04-02", "2026-12-25"]
            ),
            "store_id": ["S01"] * 4,
            "open": [1, 1, 1, 0],
            "day_of_week": ["Monday", "Tuesday", "Monday", "Saturday"],
            "month": [3, 4, 4, 12],
            "holiday": [
                "New Year's Day",
                "Christmas Day",
                "None",
                "Christmas Day"
            ],
            "event": ["None"] * 4,
            "brock_session": [0] * 4,
            "promo": [0] * 4,
            "temp_high_c": [5.0, 3.0, 4.0, 3.0],
            "precip_mm": [0.0] * 4,
            "time_trend": [100, 101, 102, 300]
        })

        forecast = predict_2026_preliminary(
            ConstantModel([100.0, 100.0, -10.0]),
            training_design.design_info,
            future
        )

        self.assertEqual(len(forecast), len(future))
        self.assertEqual(
            forecast["holiday"].tolist(),
            [
                "New Year's Day",
                "Christmas Day",
                "None",
                "Christmas Day"
            ]
        )
        self.assertEqual(
            forecast["preliminary_sales"].tolist(),
            [100.0, 103.0, 0.0, 0.0]
        )
        self.assertEqual(
            forecast["negative_prediction"].tolist(),
            [False, False, True, False]
        )

    def test_summer_temperature_change_only_affects_june_through_august(self):
        predictors = pd.DataFrame({
            "date": pd.to_datetime([
                "2026-05-31",
                "2026-06-01",
                "2026-08-31",
                "2026-09-01"
            ]),
            "temp_high_c": [20.0, 21.0, 22.0, 23.0]
        })

        adjusted = adjust_summer_temperature(
            predictors,
            2.5
        )

        self.assertEqual(
            adjusted["temp_high_c"].tolist(),
            [20.0, 23.5, 24.5, 23.0]
        )
        self.assertEqual(
            predictors["temp_high_c"].tolist(),
            [20.0, 21.0, 22.0, 23.0]
        )
