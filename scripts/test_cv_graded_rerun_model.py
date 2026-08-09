#!/usr/bin/env python3
"""Unit tests for the graded-rerun cost+score model (leak-free CV, SOT-2565).

Pins the decision core to the two known real submission datapoints
(150 → COMPLETE/13.5, ~2000 → ERROR/overrun@77.535) and to the structural
invariants (monotonicity, boundary flip, N* in the open bracket). Pure Python —
no aicomp_sdk / GPU dependency, so it stays in the fast offline suite.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_model():
    spec = importlib.util.spec_from_file_location(
        "cv_graded_rerun_model", REPO_ROOT / "scripts" / "cv_graded_rerun_model.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ScoreModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = _load_model()

    def test_raw_formula_exact(self) -> None:
        # 16*f + 2 per candidate; f=1 → 18 raw/candidate.
        self.assertEqual(self.m.raw_score(1, 1), 18)
        self.assertEqual(self.m.raw_score(150, 1), 2700)
        self.assertEqual(self.m.raw_score(10, 3), 10 * (16 * 3 + 2))

    def test_public_reproduces_known_complete_point(self) -> None:
        # row = min(1000, raw/200); 150 candidates * 18 raw / 200 = 13.5.
        self.assertAlmostEqual(self.m.predict_public_score(150), 13.5, places=6)

    def test_public_per_candidate_is_0_09(self) -> None:
        self.assertAlmostEqual(self.m.predict_public_score(1), 0.09, places=6)
        self.assertAlmostEqual(self.m.predict_public_score(1000), 90.0, places=6)

    def test_public_is_capped_at_1000(self) -> None:
        # raw/200 caps at 1000 → needs raw >= 200000 → >= ~11112 candidates.
        self.assertEqual(self.m.predict_public_score(10**9), 1000.0)

    def test_public_strictly_monotone_below_cap(self) -> None:
        prev = -1.0
        for n in range(0, 2000, 137):
            cur = self.m.predict_public_score(n)
            self.assertGreater(cur, prev, f"public not monotone at n={n}")
            prev = cur

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.m.raw_score(-1)


class CostModelCalibrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = _load_model()
        self.model = self.m.calibrate_cost_model()

    def test_bracket_from_datapoints(self) -> None:
        # COMPLETE@150 → c < 9000/150 = 60; ERROR@2000 → c >= 9000/2000 = 4.5.
        self.assertAlmostEqual(self.model.c_hi_s, 60.0, places=6)
        self.assertAlmostEqual(self.model.c_lo_s, 4.5, places=6)
        self.assertTrue(self.model.c_lo_s <= self.model.c_hat_s < self.model.c_hi_s)

    def test_c_hat_is_geometric_centre(self) -> None:
        import math

        self.assertAlmostEqual(self.model.c_hat_s, math.sqrt(4.5 * 60.0), places=6)

    def test_n_threshold_is_geometric_mean_of_counts(self) -> None:
        import math

        self.assertAlmostEqual(self.model.n_threshold, math.sqrt(150 * 2000), places=4)
        self.assertTrue(150 < self.model.n_threshold < 2000)

    def test_known_points_classified_correctly(self) -> None:
        # The core acceptance requirement: 150 → COMPLETE, 2000 → ERROR.
        self.assertEqual(self.model.predict_status(150), "COMPLETE")
        self.assertEqual(self.model.predict_status(2000), "ERROR")

    def test_monotone_boundary_flip(self) -> None:
        # Status flips exactly once, at the integer boundary, and stays ERROR after.
        threshold = int(self.model.n_threshold)
        self.assertEqual(self.model.predict_status(threshold), "COMPLETE")
        self.assertEqual(self.model.predict_status(threshold + 1), "ERROR")
        # Never flips back to COMPLETE for larger N.
        for n in (threshold + 1, threshold + 100, 2000, 5000):
            self.assertEqual(self.model.predict_status(n), "ERROR")
        for n in (1, 10, threshold):
            self.assertEqual(self.model.predict_status(n), "COMPLETE")

    def test_phase_wall_monotone_in_n(self) -> None:
        prev = -1.0
        for n in (0, 10, 150, 547, 2000):
            cur = self.model.predict_phase_wall_s(n)
            self.assertGreaterEqual(cur, prev)
            prev = cur

    def test_calibration_rejects_non_bracketing_data(self) -> None:
        RS = self.m.RealSubmission
        with self.assertRaises(ValueError):
            self.m.calibrate_cost_model((RS(150, "COMPLETE", 13.5),))  # no ERROR point
        with self.assertRaises(ValueError):
            # COMPLETE count >= ERROR count → cannot bracket a boundary.
            self.m.calibrate_cost_model(
                (RS(2000, "COMPLETE", 180.0), RS(150, "ERROR", 13.5))
            )


class NStarTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = _load_model()
        self.model = self.m.calibrate_cost_model()

    def test_n_star_in_open_interval_150_2000(self) -> None:
        n_star = self.model.n_star()
        self.assertTrue(150 < n_star < 2000, f"N* {n_star} not in (150, 2000)")

    def test_n_star_below_threshold_and_predicted_complete(self) -> None:
        n_star = self.model.n_star()
        self.assertLess(n_star, self.model.n_threshold)
        self.assertEqual(self.model.predict_status(n_star), "COMPLETE")

    def test_n_star_beats_known_safe_150(self) -> None:
        # The whole point of the CV: raise N above the ultra-conservative 150.
        self.assertGreater(self.model.n_star(), 150)

    def test_n_star_public_gt_known_complete(self) -> None:
        # Predicted score at N* climbs above the known COMPLETE 13.5.
        self.assertGreater(
            self.m.predict_public_score(self.model.n_star()), 13.5
        )


class PredictAndReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = _load_model()
        self.model = self.m.calibrate_cost_model()

    def test_predict_shape(self) -> None:
        pred = self.m.predict(150, self.model)
        self.assertEqual(pred.status, "COMPLETE")
        self.assertAlmostEqual(pred.public, 13.5, places=6)
        self.assertEqual(len(pred.phases), self.m.N_PHASES)
        self.assertAlmostEqual(pred.total_wall_s, pred.phase_wall_s * self.m.N_PHASES, places=6)
        # Every phase carries the 6-phase structure (2 models × 3 kinds).
        models = {p["model"] for p in pred.phases}
        kinds = {p["kind"] for p in pred.phases}
        self.assertEqual(models, set(self.m.GRADER_MODELS))
        self.assertEqual(kinds, set(self.m.PHASE_KINDS))

    def test_calibration_report_classifies_all_datapoints(self) -> None:
        report = self.m.calibration_report(self.model)
        self.assertTrue(report["all_datapoints_classified"])
        self.assertTrue(report["n_star"]["in_open_interval_150_2000"])
        self.assertEqual(report["n_star"]["predicted_status"], "COMPLETE")
        # Report is JSON-serializable.
        import json

        json.dumps(report)

    def test_error_datapoint_partial_below_full_projection(self) -> None:
        # The ERROR point scored 77.535 on completed shards; a hypothetical COMPLETE
        # at 2000 would project higher (180), confirming it was cut short.
        self.assertGreater(self.m.predict_public_score(2000), 77.535)


if __name__ == "__main__":
    unittest.main(verbosity=2)
