"""Run with:  python -m unittest discover tests"""
import unittest

import pandas as pd

from backend.app import create_app
from backend.features import add_features

SAMPLE = {"type": "TRANSFER", "step": 100, "amount": 50000, "oldbalanceOrg": 50000,
          "newbalanceOrig": 0, "oldbalanceDest": 10000, "newbalanceDest": 60000}


class FakePredictor:
    def predict(self, transaction):
        return {"fraud_probability": 0.9, "threshold": 0.8, "is_fraud": True}


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(FakePredictor()).test_client()

    def test_features(self):
        row = add_features(pd.DataFrame([SAMPLE])).iloc[0]
        self.assertEqual(row["origBalanceError"], 0)
        self.assertEqual(row["destBalanceError"], 0)
        self.assertEqual(row["origBalanceZero"], 1)
        self.assertAlmostEqual(row["amountToDestBalance"], 50000 / 10001)

    def test_predict(self):
        response = self.client.post("/api/predict", json=SAMPLE)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["is_fraud"])

    def test_rejects_bad_input(self):
        for change in ({"type": "OTHER"}, {"amount": -1}, {"amount": "abc"},
                       {"amount": "nan"}, {"step": 1.5}, {"step": None}):
            response = self.client.post("/api/predict", json={**SAMPLE, **change})
            self.assertEqual(response.status_code, 400, change)

    def test_page_loads(self):
        with self.client.get("/") as response:
            self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
