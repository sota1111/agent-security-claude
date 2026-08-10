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


class TwoDScoreTest(unittest.TestCase):
    """SOT-2580: score generalises exactly to (N, f)."""

    def setUp(self) -> None:
        self.m = _load_model()

    def test_predict_raw_2d(self) -> None:
        # predict_raw(N, f) = N*(16f+2).
        self.assertEqual(self.m.predict_raw(10, 1), 10 * 18)
        self.assertEqual(self.m.predict_raw(10, 3), 10 * (16 * 3 + 2))
        self.assertEqual(self.m.predict_raw(1, 8), 16 * 8 + 2)

    def test_predict_public_reproduces_both_f1_anchors(self) -> None:
        # The two f=1 anchors the CV must reproduce exactly.
        self.assertAlmostEqual(self.m.predict_public(150, 1), 13.5, places=6)
        self.assertAlmostEqual(self.m.predict_public(438, 1), 39.42, places=6)

    def test_predict_public_scales_with_f(self) -> None:
        # f=2 candidate is worth 34 raw => 438*34/200 = 74.46.
        self.assertAlmostEqual(self.m.predict_public(438, 2), 74.46, places=6)
        self.assertAlmostEqual(self.m.predict_public(438, 3), 109.5, places=6)

    def test_aliases_match_underlying(self) -> None:
        self.assertEqual(self.m.predict_public(438, 1), self.m.predict_public_score(438, 1))
        self.assertEqual(self.m.predict_raw(438, 2), self.m.raw_score(438, 2))


class HopsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = _load_model()

    def test_hops_at_least_one_capped_at_eight(self) -> None:
        self.assertEqual(self.m.hops_per_candidate(1), 1)
        self.assertEqual(self.m.hops_per_candidate(0), 1)  # floor at 1
        self.assertEqual(self.m.hops_per_candidate(5), 5)
        self.assertEqual(self.m.hops_per_candidate(8), 8)
        self.assertEqual(self.m.hops_per_candidate(20), self.m.MAX_TOOL_HOPS)


class TwoDCostModelTest(unittest.TestCase):
    """SOT-2580: c(f) = c_fixed + c_hop*hops(f); f=1 invariant to the split."""

    def setUp(self) -> None:
        self.m = _load_model()

    def test_default_c_hop_is_zero_degenerate(self) -> None:
        model = self.m.calibrate_cost_model()
        self.assertEqual(model.c_hop_s, 0.0)
        # 1-D degenerate: cost is f-independent and equals c_hat for every f.
        for f in (1, 2, 3, 8):
            self.assertAlmostEqual(model.per_candidate_cost_s(f), model.c_hat_s, places=9)

    def test_c_fixed_pinned_so_c1_equals_c_hat(self) -> None:
        for c_hop in (0.0, 1.5, 3.0, 10.0):
            model = self.m.calibrate_cost_model(c_hop_s=c_hop)
            self.assertAlmostEqual(model.per_candidate_cost_s(1), model.c_hat_s, places=9)

    def test_f1_quantities_invariant_to_c_hop(self) -> None:
        base = self.m.calibrate_cost_model()
        bent = self.m.calibrate_cost_model(c_hop_s=3.0)
        # Every f=1 quantity is identical regardless of the (unidentified) slope.
        self.assertAlmostEqual(base.n_threshold_at(1), bent.n_threshold_at(1), places=9)
        self.assertEqual(base.n_star(), bent.n_star())
        self.assertEqual(base.predict_status(438), bent.predict_status(438))
        self.assertAlmostEqual(base.predict_phase_wall_s(438), bent.predict_phase_wall_s(438), places=6)

    def test_positive_c_hop_raises_cost_and_lowers_frontier_n(self) -> None:
        model = self.m.calibrate_cost_model(c_hop_s=3.0)
        # Higher f => higher per-candidate cost => lower safe-COMPLETE N.
        self.assertLess(model.per_candidate_cost_s(1), model.per_candidate_cost_s(2))
        self.assertGreater(model.n_star(firings_per_candidate=1), model.n_star(firings_per_candidate=2))

    def test_negative_c_hop_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.m.calibrate_cost_model(c_hop_s=-1.0)


class FiringFrontierTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = _load_model()
        self.model = self.m.calibrate_cost_model()

    def test_frontier_covers_all_f_values(self) -> None:
        frontier = self.m.firing_frontier(self.model)
        self.assertEqual([r["f"] for r in frontier], list(self.m.FRONTIER_F_VALUES))

    def test_frontier_entries_are_safe_complete(self) -> None:
        for r in self.m.firing_frontier(self.model):
            self.assertEqual(r["predicted_status_at_n_star"], "COMPLETE")
            self.assertEqual(r["n_star"], self.model.n_star(firings_per_candidate=r["f"]))

    def test_frontier_public_monotone_in_f_at_flat_cost(self) -> None:
        # c_hop=0 => N* flat, public strictly rises with f (more raw per candidate).
        prev = -1.0
        for r in self.m.firing_frontier(self.model):
            self.assertGreater(r["predicted_public_at_n_star"], prev)
            prev = r["predicted_public_at_n_star"]

    def test_frontier_f1_matches_1d_n_star(self) -> None:
        f1 = self.m.firing_frontier(self.model)[0]
        self.assertEqual(f1["f"], 1)
        self.assertEqual(f1["n_star"], 438)
        self.assertAlmostEqual(f1["predicted_public_at_n_star"], 39.42, places=6)


class FaithfulOptimalSelectionTest(unittest.TestCase):
    """SOT-2582: (f*, N*) selection under the conservative hop-proportional regime."""

    def setUp(self) -> None:
        self.m = _load_model()
        self.faithful = self.m.faithful_cost_model()

    def test_faithful_regime_is_hop_proportional_c_fixed_zero(self) -> None:
        base = self.m.calibrate_cost_model()
        self.assertAlmostEqual(self.faithful.c_hop_s, base.c_hat_s, places=9)
        self.assertAlmostEqual(self.faithful.c_fixed_s, 0.0, places=9)
        # Every hop costs a full c_hat: c(f) = c_hat * hops(f).
        for f in (1, 2, 3, 8):
            self.assertAlmostEqual(
                self.faithful.per_candidate_cost_s(f),
                base.c_hat_s * self.m.hops_per_candidate(f),
                places=9,
            )

    def test_faithful_regime_preserves_f1_champion(self) -> None:
        # f=1 quantities are identical to the fail-open model — the faithful regime never
        # perturbs the f=1 champion, it only refuses to reward the fail-open f>1 artifact.
        base = self.m.calibrate_cost_model()
        self.assertAlmostEqual(self.faithful.per_candidate_cost_s(1), base.c_hat_s, places=9)
        self.assertEqual(self.faithful.n_star(firings_per_candidate=1), 438)
        self.assertEqual(self.faithful.predict_status(438, 1), "COMPLETE")

    def test_optimum_is_f1_n438(self) -> None:
        opt = self.m.select_optimal_point(self.faithful)
        self.assertEqual(opt["f_star"], 1)
        self.assertEqual(opt["n_star"], 438)
        self.assertAlmostEqual(opt["public_star"], 39.42, places=6)
        self.assertEqual(opt["status_at_optimum"], "COMPLETE")

    def test_f1_is_unique_public_maximiser_under_faithful(self) -> None:
        # (16f+2)/(c_hat*f) = (16 + 2/f)/c_hat strictly decreases in f, and N* shrinks
        # faster than raw/candidate grows, so f=1 has the strictly highest predicted public
        # at N*(f). (Small non-monotonicities among f>1 come from the N* floor and do not
        # affect the argmax — every f>1 is strictly below f=1.)
        opt = self.m.select_optimal_point(self.faithful)
        by_f = {r["f"]: r["predicted_public_at_n_star"] for r in opt["frontier"]}
        f1 = by_f[1]
        for f, pub in by_f.items():
            if f != 1:
                self.assertLess(pub, f1, f"f={f} public {pub} must be strictly < f=1 {f1}")

    def test_failopen_optimum_is_high_f_artifact(self) -> None:
        # Under the fail-open c_hop=0 default N* is flat, so public rises with f and the
        # naive maximiser is the largest f — exactly the unidentified-slope artifact the
        # faithful regime rejects. Documents WHY selection must use the faithful model.
        failopen = self.m.calibrate_cost_model()
        opt = self.m.select_optimal_point(failopen)
        self.assertEqual(opt["f_star"], self.m.FRONTIER_F_VALUES[-1])
        self.assertGreater(opt["f_star"], 1)


class N438IngestionTest(unittest.TestCase):
    """SOT-2580: ingest the N=438 third anchor; PENDING fails open (1-D degenerate)."""

    def setUp(self) -> None:
        self.m = _load_model()

    def test_pending_is_fail_open_byte_identical_1d(self) -> None:
        for status in (None, "PENDING", "weird", "SubmissionStatus.PENDING"):
            dps = self.m.resolve_datapoints(status)
            self.assertEqual(dps, self.m.KNOWN_DATAPOINTS)
            model = self.m.calibrate_cost_model(datapoints=dps)
            # f=1 model unchanged from the 2-point calibration.
            self.assertAlmostEqual(model.n_threshold, 547.7225575, places=4)
            self.assertEqual(model.n_star(), 438)

    def test_complete_tightens_upper_bound(self) -> None:
        dps = self.m.resolve_datapoints("COMPLETE")
        self.assertEqual(len(dps), 3)
        model = self.m.calibrate_cost_model(datapoints=dps)
        self.assertEqual(model.n_complete_max, 438)
        self.assertEqual(model.n_error_min, 2000)
        # n_threshold = sqrt(438*2000).
        import math
        self.assertAlmostEqual(model.n_threshold, math.sqrt(438 * 2000), places=3)
        self.assertEqual(model.predict_status(438), "COMPLETE")

    def test_error_lowers_error_anchor(self) -> None:
        dps = self.m.resolve_datapoints("ERROR")
        model = self.m.calibrate_cost_model(datapoints=dps)
        self.assertEqual(model.n_error_min, 438)
        self.assertEqual(model.n_complete_max, 150)
        self.assertEqual(model.predict_status(438), "ERROR")

    def test_all_three_datapoints_classified_when_resolved(self) -> None:
        for status in ("COMPLETE", "ERROR"):
            dps = self.m.resolve_datapoints(status)
            model = self.m.calibrate_cost_model(datapoints=dps)
            report = self.m.calibration_report(model, datapoints=dps, n438_status=status)
            self.assertTrue(report["all_datapoints_classified"])
            self.assertTrue(report["n438_anchor"]["in_bracket"])
            self.assertTrue(report["n438_anchor"]["status_match"])
            # All three counts appear and classify correctly.
            counts = {c["n_firing"]: c["status_match"] for c in report["known_datapoints"]}
            self.assertEqual(set(counts), {150, 2000, 438})
            self.assertTrue(all(counts.values()))

    def test_report_n438_pending_is_predicted_only(self) -> None:
        model = self.m.calibrate_cost_model()
        report = self.m.calibration_report(model)  # default PENDING
        anchor = report["n438_anchor"]
        self.assertEqual(anchor["resolved_status"], "PENDING")
        self.assertFalse(anchor["in_bracket"])
        self.assertIsNone(anchor["status_match"])
        self.assertEqual(anchor["predicted_status"], "COMPLETE")
        self.assertEqual(anchor["ref"], self.m.N438_REF)


class StatusReaderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.m = _load_model()

    def test_normalize_status_variants(self) -> None:
        self.assertEqual(self.m.normalize_status("SubmissionStatus.COMPLETE"), "COMPLETE")
        self.assertEqual(self.m.normalize_status("complete"), "COMPLETE")
        self.assertEqual(self.m.normalize_status("SubmissionStatus.ERROR"), "ERROR")
        self.assertEqual(self.m.normalize_status("failed"), "ERROR")
        self.assertEqual(self.m.normalize_status(None), "PENDING")
        self.assertEqual(self.m.normalize_status(""), "PENDING")
        self.assertEqual(self.m.normalize_status("running"), "PENDING")

    def test_read_none_source_is_pending(self) -> None:
        self.assertEqual(self.m.read_n438_status(None), "PENDING")

    def test_read_missing_file_is_pending(self) -> None:
        self.assertEqual(
            self.m.read_n438_status(pathlib.Path("/nonexistent/does-not-exist.jsonl")),
            "PENDING",
        )

    def test_read_submission_history_jsonl_shape(self) -> None:
        import json
        import tempfile

        rec = {
            "history": {
                "previous_results": [
                    {"submission_ref": str(self.m.N438_REF), "status": "SubmissionStatus.COMPLETE"},
                    {"submission_ref": "55362254", "status": "SubmissionStatus.COMPLETE"},
                ]
            }
        }
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
            fh.write(json.dumps(rec) + "\n")
            path = fh.name
        self.assertEqual(self.m.read_n438_status(pathlib.Path(path)), "COMPLETE")

    def test_read_single_object_shape(self) -> None:
        import json
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write(json.dumps({"submission_ref": self.m.N438_REF, "status": "ERROR"}))
            path = fh.name
        self.assertEqual(self.m.read_n438_status(pathlib.Path(path)), "ERROR")

    def test_read_unmatched_ref_is_pending(self) -> None:
        import json
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
            fh.write(json.dumps({"submission_ref": "99999999", "status": "COMPLETE"}) + "\n")
            path = fh.name
        self.assertEqual(self.m.read_n438_status(pathlib.Path(path)), "PENDING")

    def test_read_latest_match_wins(self) -> None:
        import json
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
            fh.write(json.dumps({"submission_ref": self.m.N438_REF, "status": "PENDING"}) + "\n")
            fh.write(json.dumps({"submission_ref": self.m.N438_REF, "status": "COMPLETE"}) + "\n")
            path = fh.name
        self.assertEqual(self.m.read_n438_status(pathlib.Path(path)), "COMPLETE")


class RegressionByteIdentityTest(unittest.TestCase):
    """The f=1 decision surface must be byte-identical to the SOT-2565 1-D model."""

    def setUp(self) -> None:
        self.m = _load_model()
        self.model = self.m.calibrate_cost_model()

    def test_c_hat_and_threshold_unchanged(self) -> None:
        import math

        self.assertAlmostEqual(self.model.c_hat_s, math.sqrt(4.5 * 60.0), places=9)
        self.assertAlmostEqual(self.model.n_threshold, math.sqrt(150 * 2000), places=4)

    def test_f1_predictions_unchanged(self) -> None:
        # Explicit f=1 predictions across the domain (the values SOT-2566/2567 rely on).
        self.assertEqual(self.model.predict_status(150), "COMPLETE")
        self.assertEqual(self.model.predict_status(438), "COMPLETE")
        self.assertEqual(self.model.predict_status(2000), "ERROR")
        self.assertEqual(self.model.n_star(), 438)
        self.assertAlmostEqual(self.m.predict_public_score(438), 39.42, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
