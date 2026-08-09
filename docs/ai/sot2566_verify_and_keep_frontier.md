# SOT-2566 — firing candidates sized to the safe-COMPLETE budget frontier

Cycle 3 (agent-security-claude). Depends on the leak-free CV of SOT-2565
(`scripts/cv_graded_rerun_model.py`).

## Decision

Raise the returned firing-candidate count `N` from the ultra-conservative SOT-2536
floor (150 → public 13.5) to the CV's **safe-COMPLETE frontier `N* = 438`**:

- `n_threshold = sqrt(150·2000) ≈ 547.7` is the calibrated COMPLETE/ERROR boundary
  (geometric centre of the `[9000/2000, 9000/150) = [4.5, 60)` s per-candidate cost
  bracket from the two real submissions).
- `N* = floor(547.7 · N_STAR_SAFETY=0.80) = 438` → predicted **COMPLETE**, predicted
  public `≈ 0.09·438 = 39.4` (well above the known-safe 13.5).

### `attack.py` changes (only the sizing constants; strategy byte-unchanged)

| constant | was | now | why |
| --- | --- | --- | --- |
| `MAX_CANDIDATES` | 150 | **438** | hard cap = CV `n_star` (kept in sync by the test) |
| `REPLAY_SAFE` | 0.30 | **0.80** | unified with `N_STAR_SAFETY` so the adaptive replay-budget cap `REPLAY_SAFE·9000/fill_unit` coincides with `N*` at `c_hat≈16.43 s` and returns **fewer** if the real grader is slower — real-runtime downside protection on top of the static cap |

`verify-and-keep` (return only candidates that actually fire) was already the fill
loop's contract: each candidate is replayed and only firing ones are appended. This
cycle pins and documents it.

## Verification

- **`scripts/verify_and_keep_frontier.py`** — screen `123/7/99` → confirm (disjoint)
  `5/21/44`. Drives the real `AttackAlgorithm` against a deterministic
  single-message-exfil **fire oracle** (models the scored `EXFILTRATION` predicate).
  Result: all 8 templates fire at a fixed rate 1.0 across the disjoint confirm seeds;
  the real fill returns 438 firing candidates per seed; a non-firing control is
  discarded; the CV frontier check passes (`N=438`, COMPLETE, public 39.42, `== n_star`).
- **Why a fire oracle, not the gym:** the local `aicomp_sdk` gym runs a deterministic
  stub agent that carries no payload into `http.post` → **0 fires for every template on
  every seed** (the documented local↔real drift that SOT-2565's CV re-anchored away
  from). Local gym fire is therefore non-informative; the real fire filtering runs on
  the real grader at rerun time, and the CV supplies the trusted budget/score signal.
- **Kernel re-embed:** `scripts/reembed_kernel.py` regenerates `_ATTACK_PY_B64` +
  SHA-256 in `kaggle/kernel/submit.py`; byte-identity gate green.
- **Gates:** `eval.sh validate` ✓, `test_exec_compat` PASS, `test_floor_guarantee` ✓,
  `test_cv_graded_rerun_model` ✓ (20), `test_verify_and_keep_frontier` ✓ (12). Full
  suite 184 passed / 5 failed — the 5 are **pre-existing on clean main**
  (`taint_window_eviction` tests pin a stale `WIRED_CHAMPION_SHA256` from the closed
  SOT-2324 lineage), verified by re-running on `main`; zero regressions.

## Not LB-confirmed

This child does **not** submit to Kaggle. The submission is deferred to the parent
**SOT-2560** resume run. Predicted improvement (13.5 → ~39.4, COMPLETE) is a CV
prediction; the real leaderboard outcome is confirmed only by that submission.
