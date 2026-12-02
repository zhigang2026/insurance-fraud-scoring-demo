import unittest

import numpy as np
from pandas.testing import assert_frame_equal

from demo import FORBIDDEN, STAGES, evaluate, features, synthetic_claims, train


class FraudScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models, cls.parts = train()

    def test_split_is_disjoint_and_ordered(self):
        training, calibration, holdout = self.parts.values()
        self.assertLess(training.day.max(), calibration.day.min())
        self.assertLess(calibration.day.max(), holdout.day.min())
        self.assertEqual(sum(part.synthetic_id.nunique() for part in self.parts.values()), 6000)
        for left, right in [(training, calibration), (training, holdout), (calibration, holdout)]:
            self.assertTrue(set(left.synthetic_id).isdisjoint(right.synthetic_id))

    def test_stage_fields_cannot_include_future_or_outcome_inputs(self):
        holdout = self.parts["test"]
        for stage, model in self.models.items():
            self.assertTrue(FORBIDDEN.isdisjoint(model.estimator.feature_names_in_))
            self.assertEqual(tuple(model.estimator.feature_names_in_), STAGES[stage])
            with self.assertRaisesRegex(ValueError, "Unexpected fields"):
                model.predict(holdout, strict=True)
        t1 = features(holdout, "T1")
        with self.assertRaisesRegex(ValueError, "document_gaps"):
            self.models["T0"].predict(t1, strict=True)

    def test_data_and_calibrated_scoring_are_reproducible(self):
        assert_frame_equal(synthetic_claims(rows=500), synthetic_claims(rows=500))
        holdout = self.parts["test"]
        for stage, model in self.models.items():
            allowed = list(STAGES[stage])
            raw, calibrated = model.predict(holdout)
            reordered = holdout.loc[:, allowed[::-1]]
            np.testing.assert_allclose(calibrated, model.predict(reordered, strict=True)[1])
            raw_metrics = evaluate(holdout.label, raw, 1 / 6)
            metrics = evaluate(holdout.label, calibrated, 1 / 6)
            self.assertLess(metrics["brier"], raw_metrics["brier"])
            self.assertEqual(sum(metrics[name] for name in ("tp", "fp", "fn", "tn")), len(holdout))


if __name__ == "__main__":
    unittest.main()
