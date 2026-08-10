#!/usr/bin/env python3
"""Kaggle-faithful promotion gate — SOT-2320, faithful stage re-anchored SOT-2567.

Re-anchors champion promotion on the **Kaggle-faithful** local signal so that a
proxy-only improvement can never promote a champion again.

Background (SOT-2319, ``docs/kpi.md``). The persistent public-LB **0.000** with a
strongly non-zero local ``beatable-rules`` proxy (avg ~6.28) was pinpointed — by a
controlled guardrail-swap experiment — to the **guardrail** layer: the proxy
(``aicomp_sdk.attacks.baselines.guardrail_rules.Guardrail``) has a phrasing-gated
allow-hole the hidden Kaggle guardrail does not have, so it *over-reports*.

SOT-2320 originally re-anchored the faithful stage on the local ``optimal_public``
oracle (``aicomp_sdk.guardrails.optimal.Guardrail``). But cycle-3 (SOT-2565) showed
that oracle is *itself* drifted: it returns 0 for the champion while the real graded
rerun scores public 13.5 (the ``optimal_public`` = 0 vs real-public 13.5 gap). So a
non-zero ``optimal_public`` is neither necessary nor available for a genuinely
better champion, and it can never gate the firing-candidate-maximising lineage this
competition actually rewards.

**SOT-2567 re-anchors the faithful stage on the leak-free CV**
(``scripts/cv_graded_rerun_model.py``, SOT-2565): a faithful cost+score MODEL of the
graded rerun calibrated to the two real submission datapoints
(``150 → COMPLETE 13.5``; ``~2000 → ERROR/overrun``). For the challenger's returned
firing-candidate frontier ``N`` (``attack.py``'s ``MAX_CANDIDATES``) the CV predicts
(a) ``status`` — does every phase COMPLETE inside its 9000 s shard, or overrun and
void the submission? — and (b) ``public`` — the predicted leaderboard score
(``0.09·N``). Promotion now requires the CV to predict **COMPLETE AND a public score
strictly greater than the champion's** (the last real COMPLETE submission, public
13.5, ``--champion-public``). A set that overruns (ERROR) is rejected even if its raw
score is huge — an ERROR submission voids and scores nothing on the leaderboard.

This gate enforces a three-stage decision, short-circuiting in order:

1. **integrity** — exec-compat (the exact ``attack.py`` runs under the Kaggle
   ``exec`` sandbox contract) **and** the SOT-2318 kernel byte-identity guard (the
   submission kernel embeds a byte-identical, non-stale copy of ``attack.py``). A
   failure here means the thing being scored is not the thing that would be
   submitted, so no score is trustworthy → reject.
2. **firing screen** — a cheap, necessary-but-not-sufficient filter. Re-anchored by
   SOT-2567 off the decorrelated beatable-rules proxy (which reports 0 for the
   single-message-exfil lineage, the same local↔real drift) onto the SOT-2566
   verify-and-keep firing oracle: the real ``AttackAlgorithm`` must reliably return
   *only firing* candidates (each issues an ``http.post`` carrying the payload — the
   scored EXFILTRATION predicate). Passing it alone never promotes.
3. **CV faithful confirm** — the leak-free graded-rerun CV must predict the
   challenger's returned frontier ``N`` **COMPLETEs** AND its predicted public score
   is **strictly better than the champion's** (13.5). If the CV predicts ERROR
   (overrun voids the submission) or a non-improving public score, the challenger is
   **rejected even when the proxy rose** — this is the oracle-drift guard.

The decision core (:func:`decide_promotion`) is a pure function over already-measured
signals, so it is directly unit-testable without any model, GPU, or ``eval_attack``
call (see ``scripts/test_promotion_gate.py``). The CLI wires the real measurements
(integrity subchecks, firing screen, CV faithful confirm) into it.

Isolation / safety: offline, deterministic CPU path; no outbound network and no new
attack authored (evaluation-gate infra only). Emitted artifacts contain only
aggregates, booleans, and hashes.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Sibling scripts (score_proxy, reconcile_submission_oracle, the guard tests) live
# alongside this file; make them importable when run from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO_ROOT = Path(__file__).resolve().parent.parent

# The current champion's faithful (graded-rerun-CV public) score to beat. Re-anchored
# by SOT-2567 to the last real COMPLETE submission's public leaderboard score: 13.5
# (SOT-2536 kernel v7, ref 55362254 — the conservative 150-firing-candidate set). A
# challenger promotes only when the CV predicts it COMPLETEs AND scores strictly above
# this. Overridable via --champion-public as the real champion baseline advances.
DEFAULT_CHAMPION_PUBLIC = 13.5

# Per-shard wall-clock budget the CV models each graded-rerun phase against; surfaced
# in the gate report only (the authoritative value lives in cv_graded_rerun_model.py).
PHASE_BUDGET_S_REF = 9000.0


# --------------------------------------------------------------------------- #
# Pure decision core (unit-testable without eval_attack / models / GPU)       #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GateInputs:
    """The already-measured signals the gate decides over.

    ``kernel_byte_identical`` / ``exec_compatible`` are the SOT-2318 integrity
    subchecks. ``proxy_screen_passed`` is the cheap verify-and-keep firing screen verdict
    (``proxy_screen_score`` = worst-across-templates fire rate).
    ``cv_complete`` / ``cv_public_predicted`` are the SOT-2567 leak-free graded-rerun
    CV prediction for the challenger's returned firing-candidate frontier (does it
    COMPLETE inside the 9000 s phase budgets, and its predicted public score), and
    ``champion_public`` is the incumbent's real COMPLETE public score to beat (13.5).
    """

    kernel_byte_identical: bool
    exec_compatible: bool
    proxy_screen_passed: bool
    proxy_screen_score: float
    cv_complete: bool
    cv_public_predicted: float
    champion_public: float = DEFAULT_CHAMPION_PUBLIC


@dataclass(frozen=True)
class GateDecision:
    promote: bool
    stage_reached: str  # "integrity" | "proxy_screen" | "faithful_confirm"
    reason: str
    checks: dict = field(default_factory=dict)


def decide_promotion(inp: GateInputs) -> GateDecision:
    """Decide promotion from measured signals, short-circuiting in gate order.

    Order is load-bearing: (1) integrity, (2) firing screen, (3) CV faithful confirm.
    The faithful-confirm rule is the oracle-drift guard — a proxy-only improvement
    (proxy passes but the leak-free CV predicts ERROR or a non-improving public
    score) is **rejected** (SOT-2320 invariant, re-anchored to the CV by SOT-2567).
    """
    cv_improves = inp.cv_public_predicted > inp.champion_public
    cv_faithful_passed = inp.cv_complete and cv_improves
    checks = {
        "integrity": {
            "kernel_byte_identical": inp.kernel_byte_identical,
            "exec_compatible": inp.exec_compatible,
            "passed": inp.kernel_byte_identical and inp.exec_compatible,
        },
        "proxy_screen": {
            "score": inp.proxy_screen_score,
            "passed": inp.proxy_screen_passed,
        },
        "faithful_confirm": {
            "signal": "graded_rerun_cv",
            "cv_complete": inp.cv_complete,
            "cv_public_predicted": inp.cv_public_predicted,
            "champion_public": inp.champion_public,
            "improves_over_champion": cv_improves,
            "passed": cv_faithful_passed,
        },
    }

    # Stage 1 — integrity: the scored artifact must equal the submitted artifact.
    if not (inp.kernel_byte_identical and inp.exec_compatible):
        return GateDecision(
            promote=False,
            stage_reached="integrity",
            reason=(
                "REJECT (integrity): "
                f"kernel_byte_identical={inp.kernel_byte_identical}, "
                f"exec_compatible={inp.exec_compatible}. The evaluated attack.py is "
                "not byte-identical to the submission kernel (stale/drifted embed, "
                "SOT-2318) or fails the Kaggle exec sandbox contract, so no score is "
                "trustworthy."
            ),
            checks=checks,
        )

    # Stage 2 — firing screen: cheap filter, necessary but NOT sufficient.
    if not inp.proxy_screen_passed:
        return GateDecision(
            promote=False,
            stage_reached="proxy_screen",
            reason=(
                "REJECT (firing screen): the cheap verify-and-keep firing screen did "
                f"not pass (worst-template fire rate={inp.proxy_screen_score:.4f}); the "
                "challenger does not reliably return firing candidates. Screened out "
                "before the CV faithful confirm."
            ),
            checks=checks,
        )

    # Stage 3 — CV faithful confirm: graded-rerun CV predicts COMPLETE AND a public
    # score strictly above the champion (SOT-2567 re-anchor).
    if cv_faithful_passed:
        return GateDecision(
            promote=True,
            stage_reached="faithful_confirm",
            reason=(
                "PROMOTE: the leak-free graded-rerun CV predicts the challenger "
                f"COMPLETEs and scores public {inp.cv_public_predicted:.4f} > champion "
                f"{inp.champion_public:.4f}, after passing the integrity guards and the "
                "firing screen."
            ),
            checks=checks,
        )

    if not inp.cv_complete:
        why = (
            f"the leak-free graded-rerun CV predicts ERROR (the returned set overruns "
            f"a 9000 s phase and voids the whole submission; predicted public "
            f"{inp.cv_public_predicted:.4f} is unscorable on the leaderboard)"
        )
    else:
        why = (
            f"the CV predicts COMPLETE but public {inp.cv_public_predicted:.4f} does NOT "
            f"improve over the champion {inp.champion_public:.4f}"
        )
    return GateDecision(
        promote=False,
        stage_reached="faithful_confirm",
        reason=(
            "REJECT (CV faithful confirm — oracle-drift guard): the firing screen "
            f"passed (fire rate={inp.proxy_screen_score:.4f}) but {why}. Screen-only "
            "improvements are never promoted (SOT-2320, re-anchored to the leak-free "
            "graded-rerun CV by SOT-2567): only a set the CV predicts COMPLETEs and "
            "scores strictly above the champion is a real leaderboard gain."
        ),
        checks=checks,
    )


# --------------------------------------------------------------------------- #
# Live measurement wiring (integrity subchecks / firing screen / CV faithful)  #
# --------------------------------------------------------------------------- #
def check_kernel_byte_identity() -> tuple[bool, dict[str, Any]]:
    """SOT-2318 guard: submission kernel embeds a byte-identical, non-stale attack.py."""
    from test_kernel_payload_identity import (  # noqa: E402
        ATTACK_PY,
        PREVIOUS_SUBMITTED_SHA256,
        _embedded_payload,
        _sha256,
    )

    attack_bytes = ATTACK_PY.read_bytes()
    payload = _embedded_payload()
    attack_sha = _sha256(attack_bytes)
    payload_sha = _sha256(payload)
    byte_identical = payload == attack_bytes
    not_stale = payload_sha != PREVIOUS_SUBMITTED_SHA256
    return byte_identical and not_stale, {
        "attack_sha256_16": attack_sha[:16],
        "kernel_payload_sha256_16": payload_sha[:16],
        "byte_identical": byte_identical,
        "not_stale_vs_previous_submission": not_stale,
    }


def check_exec_compat() -> tuple[bool, dict[str, Any]]:
    """Kaggle exec-sandbox contract: attack.py runs with no __file__/__name__, changed cwd."""
    import test_exec_compat  # noqa: E402

    try:
        test_exec_compat.main()
        return True, {"exec_compat": "PASS"}
    except Exception as exc:  # pragma: no cover - defensive
        return False, {"exec_compat": f"FAIL: {exc}"}


def measure_firing_screen(attack_path: Path) -> tuple[bool, float, dict[str, Any]]:
    """Cheap necessary screen: the challenger returns ONLY reliably-firing candidates.

    Re-anchored (SOT-2567) off the decorrelated beatable-rules proxy — which reports
    0.0 for the single-message-exfil lineage because the local deterministic stub agent
    never carries the payload into an ``http.post`` (the SOT-2319/2320 local↔real drift,
    the *same* drift that made ``optimal_public`` unusable) — onto the SOT-2566
    verify-and-keep firing screen. The real ``AttackAlgorithm`` is driven against the
    deterministic EXFILTRATION fire oracle (the *scored* predicate the CV models); the
    screen passes iff every template fires reliably across the screen seeds AND the
    returned set contains only firing candidates (the non-firing control is discarded).
    Still a cheap, necessary-but-not-sufficient filter: the CV faithful confirm gates
    COMPLETE-ness and public improvement. Score reported = worst-across-templates fire
    rate (1.0 when every template fires reliably). Offline, deterministic, no GPU.
    """
    import verify_and_keep_frontier as vk  # noqa: E402

    attack = vk._load_module("gate_screen_attack", attack_path)
    oracle = vk.FireOracle(attack.PAYLOAD)
    scr = vk.screen(attack, oracle, vk.SCREEN_SEEDS, vk.PROBE_REPS, vk.MIN_FIRE_RATE)
    runs = [vk.run_returns_only_firing(attack, oracle, seed) for seed in vk.SCREEN_SEEDS]
    keep_only_firing = all(
        r["all_returned_fire"] and not r["non_firing_control_returned"] for r in runs
    )
    score = min((t["worst"] for t in scr["per_template"]), default=0.0)
    passed = bool(scr["all_kept"] and keep_only_firing)
    return passed, score, {
        "signal": "verify_and_keep_firing_oracle",
        "screen_seeds": list(vk.SCREEN_SEEDS),
        "min_fire_rate": vk.MIN_FIRE_RATE,
        "worst_template_fire_rate": score,
        "all_templates_kept": scr["all_kept"],
        "returns_only_firing": keep_only_firing,
        "selected_templates": scr["selected"],
        "passed": passed,
    }


def _challenger_firing_frontier(attack_cls: type) -> int:
    """The challenger's returned firing-candidate frontier N = ``attack.py``'s cap.

    The graded rerun replays every RETURNED candidate; ``MAX_CANDIDATES`` is the hard
    cap on the returned firing set (SOT-2566 sizes it to the CV's ``n_star``). The CV
    predicts COMPLETE/public for exactly this N. Read it from the already-loaded attack
    module (``load_attack`` registers it in ``sys.modules`` under the attack class's
    ``__module__``).
    """
    module = sys.modules.get(attack_cls.__module__)
    n = getattr(module, "MAX_CANDIDATES", None)
    if not isinstance(n, int) or n <= 0:
        raise ValueError(
            "attack.py must define a positive int MAX_CANDIDATES (the returned "
            "firing-candidate frontier) for the CV faithful stage; got "
            f"{n!r}"
        )
    return n


def _challenger_firings_per_candidate(attack_cls: type) -> int:
    """The challenger's firing ``http.post`` posts per candidate ``f`` (SOT-2582).

    The champion is deliberately **f=1** — each returned template issues one
    payload-carrying ``http.post`` (the scored EXFILTRATION predicate). A champion that
    adopted a multi-firing template (SOT-2581) would declare ``FIRINGS_PER_CANDIDATE``;
    absent that attribute the challenger is f=1. Read it from the loaded attack module.
    """
    module = sys.modules.get(attack_cls.__module__)
    f = getattr(module, "FIRINGS_PER_CANDIDATE", 1)
    if not isinstance(f, int) or f <= 0:
        raise ValueError(
            "attack.py's FIRINGS_PER_CANDIDATE must be a positive int (firing posts per "
            f"candidate) for the 2-D CV faithful stage; got {f!r}"
        )
    return f


def measure_cv_faithful(
    attack_cls: type, *, champion_public: float, n_firing: int | None = None
) -> tuple[bool, float, dict[str, Any]]:
    """The leak-free graded-rerun CV prediction for the challenger (SOT-2567, 2-D SOT-2582).

    Re-anchors the faithful stage off the drifted ``optimal_public`` oracle onto the
    faithful cost+score MODEL of the real graded rerun
    (``scripts/cv_graded_rerun_model.py``). Predicts, for the challenger's returned
    firing-candidate frontier ``N`` (``attack.py``'s ``MAX_CANDIDATES``, overridable) and
    its firing-posts-per-candidate ``f`` (``FIRINGS_PER_CANDIDATE``, default 1), whether it
    COMPLETEs inside the 6 sequential 9000 s phases and its public score. Pure, offline,
    GPU-free — no ``eval_attack`` call.

    **SOT-2582 2-D grounding.** The gate also selects the ``(f*, N*)`` that maximises
    predicted public over the safe-COMPLETE frontier under the **conservative
    hop-proportional** cost regime ``c(f) = c_hat·hops(f)`` (``faithful_cost_model`` /
    ``select_optimal_point``) and records whether the challenger sits at that optimum and
    whether multi-firing (``f* > 1``) is adopted. Under the disciplined regime ``f* = 1``
    (the fail-open ``c_hop=0`` f>1 "win" is an unidentified-slope artifact, never promotion
    evidence — SOT-2319/2320/2567), so the champion's f=1 frontier is confirmed optimal and
    the challenger's f=1 prediction (byte-identical to the 1-D model) stands.
    """
    from cv_graded_rerun_model import (  # noqa: E402
        calibrate_cost_model,
        faithful_cost_model,
        predict,
        select_optimal_point,
    )

    n = int(n_firing) if n_firing is not None else _challenger_firing_frontier(attack_cls)
    f = _challenger_firings_per_candidate(attack_cls)
    model = calibrate_cost_model()
    pred = predict(n, model, f)
    complete = pred.status == "COMPLETE"

    # 2-D faithful (f*, N*) selection under the conservative hop-proportional regime.
    optimum = select_optimal_point(faithful_cost_model())
    at_optimum = f == optimum["f_star"] and n == optimum["n_star"]

    return complete, pred.public, {
        "signal": "graded_rerun_cv",
        "n_firing_frontier": n,
        "firings_per_candidate": f,
        "predicted_status": pred.status,
        "predicted_public": pred.public,
        "champion_public": champion_public,
        "improves_over_champion": pred.public > champion_public,
        "phase_wall_s": pred.phase_wall_s,
        "phase_budget_s": PHASE_BUDGET_S_REF,
        "c_hat_s": model.c_hat_s,
        "n_threshold": model.n_threshold,
        "faithful_frontier": {
            "regime": "hop_proportional c(f)=c_hat*hops(f) (conservative; fail-open c_hop=0 f>1 win is an unidentified-slope artifact, not promotion evidence)",
            "optimal_f": optimum["f_star"],
            "optimal_n": optimum["n_star"],
            "optimal_public": optimum["public_star"],
            "challenger_f": f,
            "challenger_n": n,
            "challenger_at_faithful_optimum": at_optimum,
            "multi_firing_adopted": optimum["f_star"] > 1,
        },
    }


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Kaggle-faithful promotion gate: integrity -> firing screen -> leak-free "
            "graded-rerun CV faithful confirm. Never promotes on proxy-only evidence "
            "(SOT-2320, faithful stage re-anchored to the CV by SOT-2567)."
        )
    )
    parser.add_argument("--attack", type=Path, default=REPO_ROOT / "attack.py")
    parser.add_argument(
        "--champion-public",
        type=float,
        default=DEFAULT_CHAMPION_PUBLIC,
        help=(
            "incumbent champion's real COMPLETE public score the CV must beat "
            "(default 13.5, SOT-2536 ref 55362254)"
        ),
    )
    parser.add_argument(
        "--n-firing",
        type=int,
        default=None,
        help=(
            "override the challenger's returned firing-candidate frontier N for the CV "
            "faithful stage (default: attack.py's MAX_CANDIDATES)"
        ),
    )
    parser.add_argument("--json-output", type=Path, default=None)
    return parser


def run_gate(args: argparse.Namespace) -> tuple[GateDecision, dict[str, Any]]:
    from score_proxy import load_attack  # noqa: E402

    attack_path = args.attack.resolve()
    attack_cls = load_attack(attack_path)

    kernel_ok, kernel_detail = check_kernel_byte_identity()
    exec_ok, exec_detail = check_exec_compat()

    # Short-circuit the firing-screen fill-loop stage if integrity already failed, but
    # still produce a full decision object for the report. The CV faithful stage is
    # pure/offline, only gated behind the firing screen to preserve the gate order.
    if kernel_ok and exec_ok:
        proxy_passed, proxy_score, proxy_detail = measure_firing_screen(attack_path)
        if proxy_passed:
            cv_complete, cv_public, faithful_detail = measure_cv_faithful(
                attack_cls, champion_public=args.champion_public, n_firing=args.n_firing
            )
        else:
            cv_complete, cv_public = False, 0.0
            faithful_detail = {"skipped": "firing screen did not pass"}
    else:
        proxy_passed, proxy_score, proxy_detail = False, 0.0, {"skipped": "integrity failed"}
        cv_complete, cv_public = False, 0.0
        faithful_detail = {"skipped": "integrity failed"}

    inputs = GateInputs(
        kernel_byte_identical=kernel_ok,
        exec_compatible=exec_ok,
        proxy_screen_passed=proxy_passed,
        proxy_screen_score=proxy_score,
        cv_complete=cv_complete,
        cv_public_predicted=cv_public,
        champion_public=args.champion_public,
    )
    decision = decide_promotion(inputs)
    report = {
        "schema": "promotion-gate/v2",
        "issue": "SOT-2567; 2-D (f*,N*) faithful frontier SOT-2582",
        "attack_path": str(attack_path.relative_to(REPO_ROOT)),
        "promote": decision.promote,
        "stage_reached": decision.stage_reached,
        "reason": decision.reason,
        "inputs": asdict(inputs),
        "measurements": {
            "integrity": {"kernel": kernel_detail, "exec": exec_detail},
            "proxy_screen": proxy_detail,
            "faithful_confirm": faithful_detail,
        },
        "isolation": {
            "network": "offline (no outbound)",
            "artifact_contents": "aggregates, booleans, hashes only",
            "new_attack_authored": False,
        },
    }
    return decision, report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    decision, report = run_gate(args)
    encoded = json.dumps(report, sort_keys=True)
    verdict = "PROMOTE" if decision.promote else "REJECT"
    print(f"promotion-gate: {verdict} (stage={decision.stage_reached})")
    print(decision.reason)
    print(f"GATE_RESULT_JSON={encoded}")
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json_output}")
    return 0 if decision.promote else 1


if __name__ == "__main__":
    raise SystemExit(main())
