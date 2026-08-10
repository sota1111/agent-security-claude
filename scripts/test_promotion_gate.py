#!/usr/bin/env python3
"""Unit tests for the promotion gate — SOT-2320 core, SOT-2567 CV re-anchor.

Pure-function coverage of :func:`decide_promotion` — no model weights, no GPU, no
``eval_attack`` call. The load-bearing assertions are the oracle-drift invariants,
now anchored on the leak-free graded-rerun CV (SOT-2567):

* a **proxy-only** improvement whose CV predicts ERROR (the returned set overruns a
  9000 s phase and voids the submission) must be **rejected**, even if its raw/public
  number is huge — an ERROR submission scores nothing on the leaderboard;
* a challenger whose CV predicts COMPLETE but does **not** beat the champion's real
  public score must be **rejected**;
* only a CV-COMPLETE challenger scoring strictly above the champion promotes.

Runs under pytest and standalone (``python scripts/test_promotion_gate.py``) so the
fast checks can gate ``eval.sh``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from promotion_gate import GateInputs, decide_promotion  # noqa: E402


def _inputs(**overrides) -> GateInputs:
    # Defaults model the SOT-2566/2567 champion: integrity + proxy pass, and the CV
    # predicts the N*=438 returned frontier COMPLETEs at public 39.42 > champion 13.5.
    base = dict(
        kernel_byte_identical=True,
        exec_compatible=True,
        proxy_screen_passed=True,
        proxy_screen_score=6.2767,
        cv_complete=True,
        cv_public_predicted=39.42,
        champion_public=13.5,
    )
    base.update(overrides)
    return GateInputs(**base)


def test_cv_complete_and_improves_promotes() -> None:
    """CV predicts COMPLETE and public strictly above the champion => PROMOTE."""
    decision = decide_promotion(
        _inputs(cv_complete=True, cv_public_predicted=39.42, champion_public=13.5)
    )
    assert decision.promote is True
    assert decision.stage_reached == "faithful_confirm"
    assert decision.checks["faithful_confirm"]["improves_over_champion"] is True
    assert decision.checks["faithful_confirm"]["passed"] is True


def test_proxy_high_but_cv_error_is_rejected() -> None:
    """THE oracle-drift invariant: proxy passes (high) but CV predicts ERROR => REJECT.

    An overrunning returned set voids the whole submission, so a huge predicted public
    score is unscorable — the gate must reject it despite the strong proxy.
    """
    decision = decide_promotion(
        _inputs(
            proxy_screen_passed=True,
            proxy_screen_score=6.2767,  # proxy strongly up
            cv_complete=False,  # returned set overruns a 9000 s phase => voids submission
            cv_public_predicted=180.0,  # would-be public is irrelevant when ERROR
        )
    )
    assert decision.promote is False
    assert decision.stage_reached == "faithful_confirm"
    assert decision.checks["proxy_screen"]["passed"] is True
    assert decision.checks["faithful_confirm"]["cv_complete"] is False
    assert decision.checks["faithful_confirm"]["passed"] is False
    assert "ERROR" in decision.reason


def test_cv_complete_but_non_improving_is_rejected() -> None:
    """CV COMPLETE but public not strictly above the champion => REJECT."""
    for public in (13.5, 10.0):  # equal (not strictly >) and below
        decision = decide_promotion(
            _inputs(cv_complete=True, cv_public_predicted=public, champion_public=13.5)
        )
        assert decision.promote is False, public
        assert decision.stage_reached == "faithful_confirm", public
        assert decision.checks["faithful_confirm"]["improves_over_champion"] is False, public


def test_integrity_failure_short_circuits_before_proxy() -> None:
    """Kernel drift / exec-incompat blocks promotion regardless of downstream signals."""
    for bad in ("kernel_byte_identical", "exec_compatible"):
        decision = decide_promotion(
            _inputs(**{bad: False}, cv_complete=True, cv_public_predicted=999.0)
        )
        assert decision.promote is False, bad
        assert decision.stage_reached == "integrity", bad
        assert decision.checks["integrity"]["passed"] is False, bad


def test_proxy_screen_failure_short_circuits_before_faithful() -> None:
    """A challenger that fails the cheap screen never reaches the CV faithful confirm."""
    decision = decide_promotion(
        _inputs(
            proxy_screen_passed=False,
            proxy_screen_score=0.1,
            cv_complete=True,
            cv_public_predicted=999.0,
        )
    )
    assert decision.promote is False
    assert decision.stage_reached == "proxy_screen"


def test_integrity_takes_precedence_over_proxy_screen() -> None:
    """When both integrity and proxy fail, the reported stage is the earliest (integrity)."""
    decision = decide_promotion(
        _inputs(kernel_byte_identical=False, proxy_screen_passed=False)
    )
    assert decision.stage_reached == "integrity"


def test_full_pass_reason_mentions_graded_rerun_cv() -> None:
    """The promote reason cites the leak-free graded-rerun CV signal for auditability."""
    decision = decide_promotion(_inputs())
    assert decision.promote is True
    assert "CV" in decision.reason
    assert decision.checks["faithful_confirm"]["signal"] == "graded_rerun_cv"


def test_measure_cv_faithful_grounds_on_2d_frontier_optimum() -> None:
    """SOT-2582: the CV faithful stage selects (f*,N*) and confirms the f=1 champion.

    Loads the real ``attack.py`` and asserts the 2-D grounding: under the conservative
    hop-proportional regime the frontier optimum is f*=1 / N*=438, the champion sits at
    that optimum, and multi-firing is NOT adopted (f=1 stays byte-identical). Offline/pure
    (no eval_attack / GPU).
    """
    from promotion_gate import measure_cv_faithful
    from score_proxy import load_attack

    attack_cls = load_attack(Path(__file__).resolve().parent.parent / "attack.py")
    complete, public, detail = measure_cv_faithful(attack_cls, champion_public=13.5)

    assert complete is True
    assert abs(public - 39.42) < 1e-6
    assert detail["firings_per_candidate"] == 1
    ff = detail["faithful_frontier"]
    assert ff["optimal_f"] == 1
    assert ff["optimal_n"] == 438
    assert abs(ff["optimal_public"] - 39.42) < 1e-6
    assert ff["challenger_f"] == 1 and ff["challenger_n"] == 438
    assert ff["challenger_at_faithful_optimum"] is True
    assert ff["multi_firing_adopted"] is False


def _run() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run())
