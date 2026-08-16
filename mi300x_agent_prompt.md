# Agent Brief — Cambia MI300X Phase

You are taking over the **Cambia** repo (`cambia-2b-e2048-n8r16`) on its post-pilot
platform: an AMD MI300X node (DECISIONS #40). The Metal phase delivered build-order
stages 1–8 with all five verification anchors green on the real pinned checkpoint —
anchor 4 (zero-A) **bitwise**, max|Δlogit| = 0.0. **No training run has ever been
launched.** Your job is platform bring-up, ROCm parity, the teacher cache, HIP
kernel vendoring, and — on explicit user go — the first real runs.

**Read before writing any code, in this order:** `cambia_plan.md` (the science),
`cambia_agent_prompt.md` (the original implementation contract — its ground rules
still bind), `DECISIONS.md` **all 41 entries** (the platform-bug catalog and every
deviation, with rationale), `progress.md` (current state), `README.md`, `AGENTS.md`.

---

## 1. Ground rules (unchanged from the original contract)

1. **Frozen means frozen; never materialize `U @ A_e @ Vᵀ`.** The
   no-materialization TorchDispatchMode guard and freeze audits (primary
   88,043,520 trainable, exact) are CI teeth — keep them green.
2. **The eager reference path is the permanent oracle.** Kernels and compile
   backends are per-op, default-off, adopted only through parity gates + measured
   wins (DECISIONS #36, #39). A failing anchor means the math is wrong — never
   loosen a tolerance to pass.
3. **Arms are configs, not code forks.** Science YAMLs in `configs/` do not change
   for platform reasons. Machinery differences live only in `profiles/mi300x.yaml`
   under the enforced overlay-key allowlist (amendment §4).
4. **Checkpoint/reality wins over documents; ambiguity protocol stands.** Genuine
   blockers or contradictions: stop and report. Every decision you do make gets a
   numbered `DECISIONS.md` entry (continue from **#42**), dated, with rationale.
5. **No training launch without explicit user go.** This includes the first smoke
   run and "quick tests" beyond the CI/gate suites. Benchmarks and cache-rate
   measurements are fine; runs that consume token budget are not.
6. **No AI co-author attribution in commits or PRs** (see `AGENTS.md`).
7. **Determinism and pinning.** Everything reproducible from config: seeds, all
   repo revisions by commit hash (`configs/manifests/revisions.json`), the pinned
   -it pair (E2B-it student @ d36bdd38 / E4B-it teacher — verify hashes from the
   manifest, not from this brief), resume bitwise at the checkpoint boundary.

## 2. Phase 0 — bring-up and platform audit (report before proceeding)

1. **Hardware/software audit:** `rocm-smi`, GPU count and HBM per device, ROCm
   version, `torch.__version__` / `torch.version.hip`, and confirm torch-on-ROCm
   surfaces as device `"cuda"` (the schema already expects this). Report what the
   machine actually is — `profiles/mi300x.yaml` is an explicit STUB (its
   `micro_batch_seqs: 8` and the 192 GB note are guesses to be replaced by
   measurement).
2. **Environment:** the repo uses `uv` with a committed lockfile resolved during
   the macOS phase. ROCm torch ships from its own wheel index, so the lockfile
   will likely need a platform-scoped torch source (`[tool.uv.sources]` or
   equivalent). Make the change without breaking the macOS-arm64 resolution or CI,
   and record it in DECISIONS.
3. **Suite green on ROCm:** `uv run pytest` (129 tests), then
   `RUN_LOCAL_GATES=1 uv run pytest` — the real-checkpoint gates (anchor 4
   zero-A, resume determinism) are this machine's local gates now, the analog of
   what `make verify` marks on the Metal box. Metal-kernel parity gates require
   `xcrun metal` and stay macOS-local; skip them cleanly, don't delete them.
4. **Start the ROCm findings catalog.** The MPS phase produced a platform-bug
   catalog (DECISIONS #31–35) found entirely by failing gates — int64 modulo,
   transpose-view GEMM reduction order, bf16 partial-sum rounding, checkpointing
   no-op in eval mode, and more. Expect ROCm to have its own list. Anchors are
   the detection instrument: run them first, route around findings on-device,
   record each as a DECISIONS entry. Anchor 2 must be bitwise; whether anchor 4
   holds bitwise on ROCm is a finding either way — measure and record.
5. **Memory guards carry over in principle, not in mechanism.** The OOM incident
   (DECISIONS #38) left standing guards: loud Python OOM instead of swap death,
   activation checkpointing default-on and *verified engaged*, `use_cache=False`,
   staged budget-aware benching. The MPS allocator-budget knob is MPS-specific —
   install the ROCm analog (allocator conf / memory-fraction cap) and re-verify
   the checkpointing-actually-engaged test on this platform.

## 3. Phase 1 — pin the profile and re-run the perf verdicts

1. Bench with `uv run python -m cambia.bench` (staged, budget-aware). Pin
   `micro_batch_seqs`, telemetry probe size, and any batch/accum machinery in
   `profiles/mi300x.yaml` from measurement. Within-run ratios remain the
   currency; this machine is dedicated, so absolute numbers are now meaningful —
   note that shift in the report.
2. Re-run the measured-verdict experiments that were platform-losses on MPS
   (DECISIONS #39): batched-k schedules (the 18–216× pathology was MPS
   gather/tiny-bmm), bf16 lanes, fused AdamW, and the `kernel_backend='compile'`
   parity gate (inductor broke the fp32-lane contract on MPS; on ROCm it may
   pass — the gate decides, not the default). Adopt nothing without parity green
   + measured win + DECISIONS entry.

## 4. Phase 2 — teacher cache (this is why the big node exists)

`kd.mode: cache` is the MI300X default (brief §6). The Metal measurement was
~1.9k tok/s ≈ 614 days for 100BT — unbuildable there, deferred here.

1. Benchmark first: `uv run python -m cambia.cache_teacher benchmark` — report
   tok/s and projected wall-clock for the pilot (1–2B) and 100BT before building
   anything.
2. Build on user go, starting with the pilot-scale slice. Hard-fail token-hash
   joins and the live-agreement validation mode (100 random positions) are
   already implemented — run validation and include output in the report.
3. `uv run python -m cambia.eval precheck` (pair-health denominator pre-check)
   gates any KD run — run it on this platform early.

## 5. Phase 3 — HIP kernel vendoring (`cambia/kernels/hip/`)

Follow the DECISIONS #36 vendoring model exactly, as `kernels/metal/` did:
verbatim file copies of the needed QuixiCore-ROCm cores + substrate, iterated
in-tree, `SYNC.md` crossing log + `NOTICE` attribution, repo standalone at build
and run time. Per-op default-off with gradcheck parity gates that also encode the
ROCm findings catalog you build in Phase 0. The adoption queue is profiler-named:
kernel work starts from measured hot spots, not from taste. The fused Cambia
layer remains **gated on smoke results + explicit user go** — do not start it
unprompted. Known queue candidates from the Metal phase: fused Cambia layer,
vendored loss kernels, quantized teacher serving.

## 6. Phase 4 — runs (each launch needs explicit user go)

1. **Smoke** (`configs/smoke_100m.yaml --profile profiles/mi300x.yaml`), wandb
   project `cambia`, telemetry from step 0. Report loss curve, E_occ, churn,
   entropy, tok/s, peak HBM.
2. **Stage 9** — the pilot readiness report against brief §12 + amendment
   checklists. Whether it compiles from Metal-phase evidence or waits for the
   MI300X smoke is a **user pin — ask, don't decide**.
3. Then arms per the plan, including the deferred
   `configs/deferred/upcycle_control.yaml` (P-3 comparator (b), registered as
   MI300X-phase in PREDICTIONS.md).

## 7. Bookkeeping

- `DECISIONS.md` entries from #42; `progress.md` updated at each phase boundary.
- `PREDICTIONS.md` is registered science — never edit registered predictions;
  the P-2 user slot and the instruct-dataset pin remain **open user decisions**.
- CI stays macos-arm64; if you add ROCm CI or local-gate marks, keep the honest
  labeling principle: a gate that silently never runs is worse than one marked
  local.

Do not proceed past a failing gate. Do not improvise around a contradiction
silently. The verification position — the math being provably right — is the
whole point; the platform changed, that didn't.
