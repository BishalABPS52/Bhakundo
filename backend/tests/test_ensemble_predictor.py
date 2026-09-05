import unittest

import numpy as np

from backend.ensemble_predictor import (
    AlignmentEnsemble,
    format_prediction_with_confidence,
)


class AlignmentEnsembleTests(unittest.TestCase):
    def setUp(self):
        self.ensemble = AlignmentEnsemble()

    def assert_score_matches_verdict(self, result):
        home = result["expected_score"]["home"]
        away = result["expected_score"]["away"]
        score_verdict = "home_win" if home > away else "away_win" if away > home else "draw"
        self.assertEqual(score_verdict, result["prediction"])

    def predict(self, base, lineup=None, custom=False):
        return self.ensemble.predict(
            base_proba=np.array(base),
            lineup_proba=np.array(lineup) if lineup is not None else None,
            score_pred=(1.4, 1.1),
            has_custom_formation=custom,
        )

    def test_agreement_sets_verdict_and_formats_result(self):
        for probabilities, expected in (
            ([0.70, 0.20, 0.10], "home_win"),
            ([0.20, 0.60, 0.20], "draw"),
            ([0.10, 0.20, 0.70], "away_win"),
        ):
            with self.subTest(expected=expected):
                result = self.predict(probabilities, probabilities)
                self.assertEqual(result["prediction"], expected)
                self.assertTrue(result["models_aligned"])
                self.assertTrue(format_prediction_with_confidence(result)["agreement_display"]["aligned"])
                self.assert_score_matches_verdict(result)

    def test_default_formation_weights_base_more_heavily(self):
        result = self.predict([0.70, 0.20, 0.10], [0.10, 0.20, 0.70])

        self.assertEqual(result["prediction"], "home_win")
        self.assertEqual(result["agreement"]["primary_model"], "base")
        self.assertAlmostEqual(result["probabilities"]["home_win"], 0.58)
        self.assertFalse(result["models_aligned"])
        self.assert_score_matches_verdict(result)

    def test_custom_formation_weights_lineup_more_heavily(self):
        result = self.predict([0.70, 0.20, 0.10], [0.10, 0.20, 0.70], custom=True)

        self.assertEqual(result["prediction"], "away_win")
        self.assertEqual(result["agreement"]["primary_model"], "lineup")
        self.assertAlmostEqual(result["probabilities"]["away_win"], 0.52)
        self.assert_score_matches_verdict(result)

    def test_score_lambda_cannot_override_base_only_verdict(self):
        result = self.ensemble.predict(
            base_proba=np.array([0.75, 0.15, 0.10]),
            score_pred=(0.2, 4.0),
        )

        self.assertEqual(result["prediction"], "home_win")
        self.assert_score_matches_verdict(result)


if __name__ == "__main__":
    unittest.main()