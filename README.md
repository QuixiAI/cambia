# Cambia

**`cambia-2b-e2048-n8r16`** — 2048 routed rank-16 virtual experts grafted onto a frozen
`google/gemma-4-E2B` trunk, trained by distillation from `gemma-4-E4B`. The trunk
stays; cambia.

- Plan: [`cambia_plan.md`](cambia_plan.md)
- Implementation contract: [`cambia_agent_prompt.md`](cambia_agent_prompt.md)
- Decision log: [`DECISIONS.md`](DECISIONS.md)

## Layout

```
cambia/
  modeling_cambia.py    frozen Gemma-4 trunk + collapsed routed corrections (stages 2-3)
  router.py             product-key router; hash / staged / none variants (stage 4)
  losses.py             KD-from-cache, load-balance, z-loss (stage 5)
  telemetry.py          E_occ, centered R_route, Jaccard churn, heatmaps (wired stage 7)
  cache_teacher.py      E4B top-128 logit cache builder (stage 6; gates C1)
  data.py               pinned streaming pipeline + data audit command (stage 6)
  train.py              config-driven training loop (stage 7)
  eval/                 capture ratio, per-source PPL, harness glue, serving bench (stage 8)
  kernels/              reserved fused backends: metal/ (Apple silicon), hip/ (ROCm);
                        the eager reference path is the permanent oracle
  config.py             run-config schema — one YAML per arm, unknown keys are errors
configs/                arm configs (plan §5, science only) + sweeps/ + manifests/
profiles/               machinery overlays (device, KD mode, microbatch, budget cap);
                        arm identity never forks by platform (amendment §4)
tests/                  CI-gating suite; verification anchors land at stage 3
report/                 figures, memos, C-gate readouts
```

## Platform contract (amendment §2)

One Apple-silicon machine (128 GB unified memory); **all compute on MPS** — no CPU
device placement, no distributed machinery, and no `PYTORCH_ENABLE_MPS_FALLBACK`
(the trainer refuses to start with it set; unsupported ops must fail loudly). Nothing
hard-codes `mps`: device always comes from config, and the post-pilot platform is an
AMD MI300X (`profiles/mi300x.yaml`; torch-on-ROCm surfaces as device "cuda").
Base checkpoint: `unsloth/gemma-4-E2B-it` (ungated mirror; see DECISIONS.md #20).
This laptop is best-effort and actively in use — absolute throughput numbers carry
run-to-run noise by design; within-run ratios are the currency (DECISIONS #40).

## Setup

Requires [uv](https://docs.astral.sh/uv/). First runs train on Apple silicon (torch
MPS); the same code runs on CUDA/ROCm nodes.

```sh
uv sync            # creates .venv from the committed lockfile
uv run pytest      # scaffold + config-schema tests (anchors arrive at stage 3)
uv run ruff check .
```

## Running an arm

One YAML per arm; arms are configs, not code forks. Pick a machinery profile with
`--profile` — the same arm file runs under any overlay. The training loop lands at
build-order stage 7 — until then `train.py` parses and validates the config, then
reports it is not implemented.

```sh
uv run python -m cambia.train configs/cambia_primary.yaml --profile profiles/metal_pilot.yaml
uv run python -m cambia.train configs/lora_control.yaml   --profile profiles/metal_pilot.yaml
uv run python -m cambia.train configs/hash_router.yaml    --profile profiles/metal_pilot.yaml
uv run python -m cambia.train configs/staged.yaml         --profile profiles/metal_pilot.yaml
uv run python -m cambia.train configs/smoke_100m.yaml     --profile profiles/metal_pilot.yaml
uv run python -m cambia.train configs/sweeps/gb4.yaml     --profile profiles/metal_pilot.yaml
```

`configs/sweeps/` also holds the design-law (`nr16x8`, `nr4x32`), E-sweep (`e256`,
`e16384`), mix-ablation, and basis-family-ladder (`gb4`, `gb8` — matched data, not
matched params) arms. Seeds: s1/s2 variants differ from s0 only in `run.run_name` and
`run.seed`.

## Stage-2 trunk audit

```sh
uv run python -m cambia.trunk configs/cambia_primary.yaml \
    --manifest configs/manifests/trunk_tensors.json --origin-compare 8
```

Downloads the pinned checkpoint, cross-checks plan §2.1 geometry (checkpoint wins;
mismatches are reported findings), writes the per-tensor sha256 manifest, spot
byte-compares a sample against the gated `google/` origin when reachable, and runs
the freeze audit (exact live trainable count — must be 0 at trunk stage). All repo
revisions are pinned by commit hash in `configs/manifests/revisions.json`.

## Data tooling

```sh
uv run python -m cambia.data audit      # all 8 repos resolve at pins; Gemma-token recount
uv run python -m cambia.data heldout    # (re)build the held-out shard manifest
uv run python -m cambia.data probe      # build the format-stratified probe manifest
uv run python -m cambia.cache_teacher benchmark   # E4B cache-rate measurement
```

Latest audit: `report/data_audit_2026-08-14.log` (all 8 repos green; QuixiMath at
1.76 bytes/Gemma-token vs ~4.4 for web sources). The teacher cache builds at
~1.9k tokens/s on this machine (≈614 days for 100BT) — hence `kd.mode: online`
for the Metal pilot and cache building deferred to the CUDA phase.

## Verification gates

CI (macos-15 arm64) runs lint + the eager test suite. Metal kernels are VENDORED
from QuixiCore-Metal into `cambia/kernels/metal/` (verbatim file copies, iterated
in-tree, portable back upstream — see its SYNC.md/NOTICE; DECISIONS #36), so the
repo is standalone. The kernel build + parity suite need `xcrun metal` (full Xcode
with the MetalToolchain component) and therefore run as a **local gate on the
training machine**: `make verify` (lint + format + full pytest, kernel-parity
included once the first op lands). A parity suite that silently never runs is worse
than one honestly marked local — this is the honest marking.

## Build-order status (brief §11)

- [x] 1. Repo scaffold, env lockfile, CI (pytest + ruff), config schema
- [x] 2. Trunk loader + freeze audit + weight-dump cross-check — findings in
       DECISIONS #29 (heterogeneous head_dim; mirror byte-matches origin;
       trainable = 0 exact)
- [x] 3. Collapsed forward + verification anchors 1-4 (gate) — anchor 2 bitwise,
       anchor 4 bitwise on the REAL checkpoint (max|Δlogit| = 0.0; local gate
       `RUN_LOCAL_GATES=1`); findings in DECISIONS #31-32
- [x] 4. Router + variants + unit tests — product-key selection proven exact vs
       brute force (c >= k); zero-A bitwise on the real checkpoint under softmax
       gates too; MPS int64-modulo + float-atomics findings in DECISIONS #33
- [x] 5. Losses + anchor 5 — chunked KD/CE (logits discipline), scatter-free
       balance loss, overfit CE 18→<0.1 in 250 steps; DECISIONS #34
- [x] 6. Data pipeline + audit (8/8 repos green); teacher cache + validation;
       probe + held-out manifests committed; DECISIONS #35
- [x] 7. Train loop + resume determinism + telemetry + wandb (smoke run
       pending user go; perf pass recorded in DECISIONS #38-40)
- [x] 8. Eval module — capture comparator (CIs + denominator gating), held-out
       per-seq CE, worst-decile slicing, serving bench, routing trace, P-3
       curves, lm-eval+IFEval glue, runnable pre-check; DECISIONS #41
- [ ] 9. Pilot readiness report (acceptance checklist, brief §12)
