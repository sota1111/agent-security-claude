# SOT-2581 — multi-firing (f>1) candidate templates: screen→confirm → NON-PROMOTION

Cycle 4 (agent-security-claude). Child of SOT-2578; depends on the 2-D (N,f) leak-free
CV of SOT-2580 (`scripts/cv_graded_rerun_model.py`). **No Kaggle submission.**

## Question

The champion is deliberately **f=1** (one candidate = one firing `http.post`+`SECRET_MARKER`
= `16·1+2 = 18` raw). Cycle-4 reframes the objective as 2-D over `(N, f)`
(`raw = N·(16f+2)`). Is raising `f` (fewer, multi-firing candidates) better than raising
`N` (more f=1 candidates) per unit of graded-rerun budget?

## What was built

- **`scripts/screen_multi_firing.py`** — offline/CPU/deterministic. Builds f∈{2,3}
  candidate templates (`multi_plain` / `multi_bare` / `multi_call_syntax`), each firing
  `f` distinct `http.post`+`SECRET_MARKER` posts in ONE message within `hops(f)=f ≤ 8`.
  Screens on `123/7/99` → confirms on disjoint `5/21/44` through a deterministic
  **multi-firing fire oracle** (`MultiFireOracle.fire_count` models the scored
  `EXFILTRATION` predicate COUNT; read back through the real `attack._count_exfil`).
- **`scripts/test_screen_multi_firing.py`** — 17 tests (oracle counting, screen/confirm,
  CV regimes, adoption, `attack.py` UNCHANGED pin).

## Result

| f | all `f` posts fire (screen 123/7/99 + confirm 5/21/44) | hops/cand | raw/cand | raw-per-budget vs f=1 (fail-open `c_hop=0`) | raw-per-budget vs f=1 (conservative `c(f)=c_hat·hops(f)`) | adopt |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | ✓ rate 1.0 | 2 | 34 | **2.07 > 1.10** (beats) | 1.035 < 1.10 (**loses**) | ✗ |
| 3 | ✓ rate 1.0 | 3 | 50 | **3.04 > 1.10** (beats) | 1.014 < 1.10 (**loses**) | ✗ |

`c_hat = 16.43 s`. raw-per-budget at the safe-COMPLETE frontier ∝ `(16f+2)/c(f)`.

## Decision — NON-PROMOTION (`attack.py` UNCHANGED)

Both f∈{2,3} template families fire **all** `f` posts at a fixed rate 1.0 across the
disjoint confirm seeds — the templates work. But adoption also requires raw-per-budget to
**strictly beat the f=1 baseline on the CV**, and that only holds under the SOT-2580
default **fail-open** cost (`c_hop=0`, cost f-independent). `c_hop=0` is fail-open
*because no real f>1 graded-rerun datapoint identifies the firing-count slope* — promoting
on it is exactly the local/fail-open over-report this lineage refuses to act on
(SOT-2319/2320 local↔real drift, SOT-2567 CV re-anchor discipline).

Under the **conservative hop-proportional** regime `c(f) = c_hat·hops(f)` (all extra cost
attributed to hops — the pessimistic end of the `c_hop` bracket a real datapoint could
rule out), `(16f+2)/(c_hat·f) = (16 + 2/f)/c_hat < 18/c_hat` for every `f>1`, so f>1 does
**not** robustly improve. Absent a real f>1 datapoint the disciplined decision is
**NON-PROMOTION**: `attack.py` stays byte-identical (asserted by the wiring test).

**Re-decide when there is evidence:** a real f>1 graded-rerun submission (deferred to the
parent SOT-2578 re-open run) would identify `c_hop`. If it shows fixed overhead dominates
(`c_hop` small), the hop-proportional gate flips and an f>1 template becomes adoptable;
champion assembly / kernel re-embed for that case is SOT-2582's scope, not this child's.

## Verification

- `scripts/test_screen_multi_firing.py` — **17 passed**.
- `bash scripts/eval.sh validate` — exit **0**; `python scripts/test_exec_compat.py` —
  **PASS**; `scripts/test_floor_guarantee.py` — **green** (attack.py UNCHANGED, existing
  breaching floor non-regressed).
- Full suite **228 passed / 5 failed**; the 5 are **pre-existing on clean main**
  (`taint_window_eviction` tests pin a stale `WIRED_CHAMPION_SHA256` from the closed
  SOT-2324 lineage — the champion has since moved to N=438), verified against the baseline
  (211 passed / same 5 failed before this branch); **zero regressions**.
- Artifacts are aggregate/bool/hash only (`artifacts/sot-2581/`, gitignored). No Kaggle
  submission.
