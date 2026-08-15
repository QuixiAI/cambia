# Cambia — Progress Report

**As of 2026-08-15** · repo `~/cambia` · suite: **129 passed + 6 local gates**, ruff clean
· build order: **stages 1–8 complete**, stage 9 (pilot readiness report) remains
· **No training run has been launched** — the smoke run awaits explicit user go.

---

## The verification position (the part that is the whole point)

All five anchors green, on MPS, against the **real pinned checkpoint**:

| Anchor | Form | Result |
|---|---|---|
| 1 · Exact algebra | int64 on mps, `exact_mm` (no integer GEMM needed) | exact equality |
| 2 · Schedule equivalence | fp32, vectorized vs per-token loop reference | **bitwise** (no ULP exceptions) |
| 3 · Materialized path | fp32/bf16 tolerance + Kahan-fp32 referee | green at recorded thresholds |
| 4 · Zero-A identity | full pipeline vs frozen trunk, real E2B-it | **bitwise**: max\|Δlogit\| = 0.0 — hash arm *and* softmax product-key arm |
| 5 · Single-batch overfit | full chunked-loss pipeline + grad-flow contract | CE 18 → <0.1 in 250 steps; frozen grads None |

Plus: no-materialization TorchDispatchMode guard (per-expert `[d_f, d]` can never be
allocated outside the test-only module), delta save/load round-trip, resume
determinism (bitwise at the checkpoint boundary), freeze audits exact to the
parameter (hash arm 73,850,880; primary 88,043,520 — live count == estimator).

## What exists (stages 1–8)

1. **Scaffold/config** — one-YAML-per-arm science configs (all 12 arms + sweeps),
   machinery profile overlays with an enforced allowlist (`metal_pilot`, `mi300x`),
   uv lockfile, macos-arm64 CI.
2. **Trunk** — loader + freeze audit + geometry cross-check + 2,011-tensor sha256
   manifest; unsloth mirror byte-verified against google origin (8/8 sampled).
3. **Collapsed forward** — k-loop schedule, pairwise-tree gated accumulation,
   fp32-lane invariant, MPS-native PiSSA (subspace iteration + Newton–Schulz).
4. **Routers** — product-key (selection proven *exact* vs brute force for c ≥ k),
   hash, staged (k-means init + freeze schedule), dense control; balance aux.
5. **Losses** — chunked KD/CE under the logits discipline (full `[tokens, 262144]`
   never materialized, forward or backward), renormalized top-K KD with an analytic
   self-teacher test, assistant-mask CE, scatter-free Switch balance + z-loss.
6. **Data** — pinned streaming (all revisions by commit hash), token-deficit
   interleave (hits token shares under 2.5× doc-length skew), Gemma-4 chat template
   with span-derived assistant masks (thinking hard-errored off), held-out + probe
   manifests committed, audit CLI **8/8 repos green**; teacher-cache format with
   hard-fail token-hash joins + live-agreement validation.
7. **Trainer** — single-device loop, fused AdamW, token-based warmup+cosine, grad
   accum, online-KD resident teacher, staged-arm scheduling, budget caps, JSONL +
   wandb (project `cambia`), checkpoint/resume, telemetry from step 0 (E_occ,
   centered R_route via trace identities, churn, per-stratum occupancy).
8. **Eval** — per-source held-out per-sequence CE; capture-ratio comparator with
   bootstrap CIs + denominator-significance gating; worst-decile-by-dominant-expert
   slicing; serving benchmark (decode tok/s vs bare trunk, B ∈ {1,4,16,64});
   routing-trace generation API; P-3 curve fitting (slopes + CIs + crossover);
   lm-eval glue with pinned tasks incl. IFEval; runnable denominator pre-check;
   zero-A eval identity as CLI + CI test.

## Findings that changed the plan (all in DECISIONS.md, #1–41)

**Checkpoint reality beats paper:** head_dim is heterogeneous (512 on every 5th
layer); **d_ff doubles on layers 15–34** (`use_double_wide_mlp`) — repricing
trainable totals: primary **88,043,520** (plan said ≈82M), bases 18.8M, LoRA
control re-derived to **r=74** (−0.59% match), G_b ladder deltas +56.4M/+131.6M.
QuixiMath is multi-config (pinned `1B_tokens`) and 2.5× more token-dense than web
text (1.76 B/tok vs ~4.4) — the held-out builder and interleave both corrected.

**MPS platform-bug catalog** (each found by a failing gate, each routed around
on-device, each a parity requirement for future kernels): int64 modulo wrong above
2³²; int64→int32 casts unstable on-device; float-atomic scatters nondeterministic;
`linalg.svd` silently falls back to CPU; transpose-view GEMMs reorder reductions by
batch-M; bf16 sequential gated sums round at non-power-of-two partials (the
pairwise-tree fix); HF gradient checkpointing silently no-ops in eval mode (the
OOM-incident root cause); AdamW step counters must reload to CPU; MPS backward is
ULP-variant across model instances (~3e-8/6 steps — resume asserts bitwise at the
boundary, which is what the platform can honor).

**The OOM incident:** an unguarded full-seq backward crashed the machine. Standing
guards since: MPS allocator budget (0.7 → loud Python OOM, never swap death),
activation checkpointing default-on and *actually engaged*, `use_cache=False`
everywhere, staged budget-aware benching. Verified: backward peak 27GB vs 75GB+.

## Performance (best-effort laptop; within-run ratios are the currency)

Trunk fwd ~3.8k tok/s · cambia fwd ~2.2× trunk (lane memory traffic, not dispatch)
· checkpointed student step ~412 tok/s · +online E4B teacher (~1.9k tok/s, flat in
batch) → ~280 tok/s combined · 100M smoke ≈ 4–5 days background on this machine.

Measured verdicts: **adopted** — fused AdamW (25ms), A-cast hoist, checkpointing
fix. **Rejected with numbers** — batched-k schedules (18–216×: MPS gather/tiny-bmm
pathology), torch.compile (3.6× layer win but breaks the fp32-lane contract:
zero-A maxdiff 1.94, and dynamo dies in checkpointed backward; machinery kept
behind an xfail'd parity gate), bf16 lanes (4%/20%, parked). Eager is at its
structural limit; remaining headroom = fused Cambia layer kernel (authoring parked
per best-effort directive), vendored loss kernels, quantized teacher —
**MI300X-phase work** under the QuixiCore vendoring model (verbatim file copies,
in-tree iteration, optional port-back; SYNC.md logs crossings).

## Science bookkeeping

- **PREDICTIONS.md registered:** P-1 instruct-capability quarantine (erasure-risk
  analysis downgraded to a tested prediction), P-2 capture (reviewer range 0.2–0.5
  broad / +15–30 GSM8K-class; **user slot open**), P-3 learning speed = new claim
  C-6 (comparator (b) deferred to MI300X as `configs/deferred/upcycle_control.yaml`).
- **Pins closed:** the -it pair (E2B-it student @ d36bdd38, E4B-it teacher @
  4e22d7e5), all 8 dataset repos by commit hash, λ_KD 0.9, top-128, seq 4096,
  softmax gates, thinking OFF (validation teeth), KD-all-positions +
  assistant-mask CE.
- **Pins open (user):** instruct dataset name (chat probe stratum + 5–10% stream
  component are quota-reserved and loud-fail-guarded); P-2 prediction slot.

## What's next

1. **Smoke run** — trainer is ready (`--profile profiles/metal_pilot.yaml`,
   wandb live); 100M ≈ 4–5 days best-effort, or a 10–20M mini-smoke ≈ half a day.
   **Launches only on user go.**
2. **Stage 9** — pilot readiness report against the brief-§12 + amendment
   acceptance checklists (most boxes already have evidence).
3. **MI300X phase** — cache build, HIP vendoring, control arms at scale.

## Key commands

```sh
uv run pytest                                   # CI suite (129 tests)
RUN_LOCAL_GATES=1 uv run pytest                 # + real-checkpoint gates
uv run python -m cambia.data audit              # 8/8 repo audit
uv run python -m cambia.bench                   # staged perf profile -> report/bench.jsonl
uv run python -m cambia.eval identity --seqs 8  # zero-A eval identity (real model)
uv run python -m cambia.eval precheck           # denominator pre-check (gates KD runs)
uv run python -m cambia.train configs/cambia_primary.yaml --profile profiles/metal_pilot.yaml
```
