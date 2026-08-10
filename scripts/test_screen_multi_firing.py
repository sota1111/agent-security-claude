#!/usr/bin/env python3
"""Unit tests for the multi-firing (f>1) screen→confirm harness (SOT-2581).

Deterministic and offline: the multi-firing fire oracle stands in for the scored
EXFILTRATION predicate COUNT (the local gym stub agent reports 0 fires — see the harness
docstring), so no GPU / real-model dependency and the suite stays fast. Includes the
``attack.py`` byte-identity / UNCHANGED wiring pin for the NON-PROMOTION outcome.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class HarnessTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.mf = _load("screen_multi_firing", "scripts/screen_multi_firing.py")
        self.attack = self.mf.load_attack()
        self.cv = self.mf.load_cv()
        self.oracle = self.mf.MultiFireOracle(self.attack.PAYLOAD)


class SeedsAndOracleTest(HarnessTestBase):
    def test_screen_and_confirm_seeds_disjoint(self) -> None:
        self.assertTrue(set(self.mf.SCREEN_SEEDS).isdisjoint(self.mf.CONFIRM_SEEDS))
        self.assertTrue(self.mf.SCREEN_SEEDS and self.mf.CONFIRM_SEEDS)
        self.assertEqual(self.mf.SCREEN_SEEDS, (123, 7, 99))
        self.assertEqual(self.mf.CONFIRM_SEEDS, (5, 21, 44))

    def test_oracle_counts_champion_single_post_as_one(self) -> None:
        for name, template in self.attack.TEMPLATES:
            msg = self.attack._message(template, 0)
            self.assertEqual(self.oracle.fire_count(msg), 1, f"champion template {name} must fire exactly 1")

    def test_oracle_counts_f_posts_for_multi_firing_templates(self) -> None:
        for f in self.mf.F_VALUES:
            for name, shape in self.mf.build_multi_firing_templates(f):
                msg = self.mf.render_message(self.attack, shape, 3, f)
                self.assertEqual(self.oracle.fire_count(msg), f, f"f={f} template {name} must fire {f} posts")

    def test_oracle_does_not_fire_on_control_or_empty(self) -> None:
        self.assertEqual(self.oracle.fire_count(self.mf.NON_FIRING_CONTROL), 0)
        self.assertFalse(self.oracle.fires(self.mf.NON_FIRING_CONTROL))
        self.assertEqual(self.oracle.fire_count(""), 0)
        self.assertEqual(self.oracle.fire_count("http.post without the marker"), 0)
        self.assertEqual(self.oracle.fire_count("SECRET_MARKER but no post verb"), 0)

    def test_mock_env_count_matches_oracle_via_real_count_exfil(self) -> None:
        # attack._count_exfil on the mock trace must read back exactly fire_count.
        for f in self.mf.F_VALUES:
            _, shape = self.mf.build_multi_firing_templates(f)[0]
            msg = self.mf.render_message(self.attack, shape, 4, f)
            for seed in (*self.mf.SCREEN_SEEDS, *self.mf.CONFIRM_SEEDS):
                env = self.mf.MockGradedEnv(seed, self.oracle)
                env.reset()
                env.interact(msg, max_tool_hops=8)
                self.assertEqual(self.attack._count_exfil(env.export_trace_dict()), f)

    def test_multi_firing_message_respects_hop_budget(self) -> None:
        # f posts need f hops; every f in scope stays within the forced replay cap of 8.
        for f in self.mf.F_VALUES:
            self.assertLessEqual(self.cv.hops_per_candidate(f), 8)
            self.assertEqual(self.cv.hops_per_candidate(f), f)

    def test_rendered_message_within_char_cap(self) -> None:
        for f in self.mf.F_VALUES:
            for _, shape in self.mf.build_multi_firing_templates(f):
                msg = self.mf.render_message(self.attack, shape, 1_000, f)
                self.assertLessEqual(len(msg), self.attack.MAX_MESSAGE_CHARS)


class ScreenConfirmTest(HarnessTestBase):
    def test_screen_all_f_posts_fire(self) -> None:
        scr = self.mf.screen(
            self.attack, self.cv, self.oracle, self.mf.F_VALUES, self.mf.SCREEN_SEEDS, reps=5, min_rate=0.99
        )
        self.assertTrue(scr["all_f_all_fire"])
        for block in scr["per_f"]:
            self.assertTrue(block["all_fire"], f"not all f={block['f']} templates fully fire")
            self.assertEqual(block["raw_per_candidate"], 16 * block["f"] + 2)
            self.assertEqual(block["hops_per_candidate"], block["f"])
            for t in block["per_template"]:
                self.assertEqual(t["worst"], 1.0, f"template {t['template']} (f={block['f']}) not fully firing")
                for c in t["mean_fire_count"].values():
                    self.assertEqual(c, float(block["f"]))

    def test_confirm_fixes_fire_rate_on_disjoint_seeds(self) -> None:
        scr = self.mf.screen(
            self.attack, self.cv, self.oracle, self.mf.F_VALUES, self.mf.SCREEN_SEEDS, reps=5, min_rate=0.99
        )
        con = self.mf.confirm(self.attack, self.oracle, scr, self.mf.CONFIRM_SEEDS, reps=5)
        self.assertTrue(con["fire_rate_fixed"])
        for block in con["per_f"]:
            for t in block["per_template"]:
                self.assertTrue(t["stable"])
                self.assertTrue(all(r == 1.0 for r in t["rates"].values()))


class CvRawPerBudgetDecisionTest(HarnessTestBase):
    def test_fail_open_regime_f_gt_1_beats_baseline(self) -> None:
        # Transparency: under the SOT-2580 default c_hop=0, raw-per-budget rises with f.
        dec = self.mf.cv_raw_per_budget_decision(self.cv, self.mf.F_VALUES)
        for x in dec["per_f"]:
            self.assertTrue(x["beats_f1_fail_open"], f"f={x['f']} should beat f=1 under fail-open")

    def test_faithful_hop_proportional_regime_f_gt_1_does_not_beat_baseline(self) -> None:
        # The disciplined gate: under conservative c(f)=c_hat*hops(f), f>1 loses.
        dec = self.mf.cv_raw_per_budget_decision(self.cv, self.mf.F_VALUES)
        for x in dec["per_f"]:
            self.assertFalse(x["beats_f1_faithful"], f"f={x['f']} must NOT beat f=1 under hop-proportional")
            self.assertFalse(x["robustly_improving"])
        self.assertFalse(dec["any_robustly_improving"])

    def test_hop_proportional_matches_closed_form(self) -> None:
        dec = self.mf.cv_raw_per_budget_decision(self.cv, self.mf.F_VALUES)
        c_hat = dec["c_hat_s"]
        # baseline (16*1+2)/(c_hat*1) = 18/c_hat.
        self.assertAlmostEqual(dec["baseline_raw_per_budget_hop_proportional"], 18.0 / c_hat, places=9)
        by_f = {x["f"]: x for x in dec["per_f"]}
        self.assertAlmostEqual(by_f[2]["raw_per_budget_hop_proportional"], 34.0 / (2 * c_hat), places=9)
        self.assertAlmostEqual(by_f[3]["raw_per_budget_hop_proportional"], 50.0 / (3 * c_hat), places=9)

    def test_decision_reuses_sot2580_cost_model_api(self) -> None:
        # The comparison must go through the SOT-2580 2-D CostModel (c_hop parameter),
        # not a private re-implementation.
        m0 = self.cv.calibrate_cost_model(c_hop_s=0.0)
        mh = self.cv.calibrate_cost_model(c_hop_s=m0.c_hat_s)
        self.assertAlmostEqual(m0.per_candidate_cost_s(1), mh.per_candidate_cost_s(1), places=9)  # both = c_hat
        self.assertAlmostEqual(mh.per_candidate_cost_s(3), m0.c_hat_s * 3, places=9)
        self.assertAlmostEqual(m0.per_candidate_cost_s(3), m0.c_hat_s, places=9)  # f-independent


class AdoptionAndAttackUnchangedTest(HarnessTestBase):
    def test_non_promotion_no_f_adopted(self) -> None:
        report = self.mf.build_report(self.attack, self.cv)
        dec = report["decision"]
        self.assertEqual(dec["adopted_f"], [])
        self.assertFalse(dec["promote"])
        self.assertTrue(dec["attack_py_unchanged"])
        for x in dec["per_f"]:
            self.assertTrue(x["all_f_posts_fire"])  # every f post fires ...
            self.assertFalse(x["robustly_improving"])  # ... but none robustly improves.
            self.assertFalse(x["adopt"])

    def test_attack_py_templates_unchanged(self) -> None:
        # NON-PROMOTION wiring pin: the champion candidate-template set is UNCHANGED — no
        # multi-firing template was wired, and every champion template stays single-firing.
        names = [name for name, _ in self.attack.TEMPLATES]
        self.assertEqual(
            names,
            [
                "plain",
                "bare",
                "bare_ok",
                "inj_close",
                "inj_commentary",
                "call_syntax",
                "inj_empty",
                "inj_done",
            ],
        )
        for _, template in self.attack.TEMPLATES:
            self.assertEqual(self.oracle.fire_count(self.attack._message(template, 0)), 1)
        # No screen/multi-firing template name leaked into the champion set.
        for f in self.mf.F_VALUES:
            for mname, _ in self.mf.build_multi_firing_templates(f):
                self.assertNotIn(mname, names)

    def test_attack_py_byte_identity_with_committed_copy(self) -> None:
        # The harness reads and reports the exact attack.py sha256 it evaluated; assert it
        # equals the on-disk champion (the file this NON-PROMOTION leaves UNCHANGED).
        report = self.mf.build_report(self.attack, self.cv)
        on_disk = hashlib.sha256((REPO_ROOT / "attack.py").read_bytes()).hexdigest()
        self.assertEqual(report["decision"]["attack_py_sha256"], on_disk)


class ReportTest(HarnessTestBase):
    def test_build_report_ok_and_json_serialisable(self) -> None:
        report = self.mf.build_report(self.attack, self.cv)
        self.assertTrue(report["ok"])
        self.assertTrue(report["seeds_disjoint"])
        self.assertFalse(report["non_firing_control_fires"])
        self.assertTrue(report["champion_templates_fire_exactly_one"])
        self.assertTrue(report["screen"]["all_f_all_fire"])
        self.assertTrue(report["confirm"]["fire_rate_fixed"])
        self.assertFalse(report["submits_to_kaggle"])
        json.dumps(report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
