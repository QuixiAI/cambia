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
configs/                arm configs (plan §5) + sweeps/ + manifests/
tests/                  CI-gating suite; verification anchors land at stage 3
report/                 figures, memos, C-gate readouts
```

## Setup

Requires [uv](https://docs.astral.sh/uv/). First runs train on Apple silicon (torch
MPS); the same code runs on CUDA/ROCm nodes.

```sh
uv sync            # creates .venv from the committed lockfile
uv run pytest      # scaffold + config-schema tests (anchors arrive at stage 3)
uv run ruff check .
```

## Running an arm

One YAML per arm; arms are configs, not code forks. The training loop lands at
build-order stage 7 — until then `train.py` parses and validates the config, then
reports it is not implemented.

```sh
uv run python -m cambia.train configs/cambia_primary.yaml   # arm 1: the model
uv run python -m cambia.train configs/lora_control.yaml     # arm 2: conditionality control
uv run python -m cambia.train configs/hash_router.yaml      # arm 3: router-intelligence control
uv run python -m cambia.train configs/staged.yaml           # arm 4: staged curriculum
uv run python -m cambia.train configs/smoke_100m.yaml       # 100M-token smoke run
uv run python -m cambia.train configs/sweeps/nr16x8.yaml    # design-law / E sweeps ...
```

Seeds: s1/s2 arm variants differ from s0 only in `run.run_name` and `run.seed`.

## Build-order status (brief §11)

- [x] 1. Repo scaffold, env lockfile, CI (pytest + ruff), config schema
- [ ] 2. Trunk loader + freeze audit + weight-dump cross-check
- [ ] 3. Collapsed forward + verification anchors 1-4 (gate)
- [ ] 4. Router + variants + unit tests
- [ ] 5. Losses + anchor 5 (single-batch overfit)
- [ ] 6. Data pipeline + audit; teacher-cache builder + validation mode
- [ ] 7. Train loop + resume test + telemetry; 100M smoke run
- [ ] 8. Eval module; zero-A eval identity
- [ ] 9. Pilot readiness report (acceptance checklist, brief §12)
