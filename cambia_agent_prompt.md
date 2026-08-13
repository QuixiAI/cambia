# Agent Brief — Implement the Cambia Training & Inference Stack

You are implementing the codebase for **Cambia** (`cambia-2b-e2048-n8r16`): 2048 routed rank-16 "virtual experts" grafted onto a frozen `google/gemma-4-E2B` trunk, trained by distillation from `gemma-4-E4B`. The attached `cambia_plan.md` is the authoritative plan — read it fully before writing any code. This brief is the implementation contract: the exact math, the build order, the tests that gate progress, and the decisions you may not make silently.

**Mission:** deliver the repo described in `cambia_plan.md` §8 — modeling, router, losses, telemetry, teacher-cache builder, training loop, eval harness, and the CI verification suite — to the point where milestone **C0.5** (pilot) can run: all five verification anchors green, single-batch overfit demonstrated, throughput and teacher-cache rate benchmarked on 1–2B tokens.

---

## 1. Ground rules

1. **Frozen means frozen.** Every parameter of the Gemma trunk — LM weights, attention, embeddings, per-layer-embedding (PLE) table, vision tower, audio tower, norms, `layer_scalar` — has `requires_grad=False`. The optimizer sees only: A-table, bases U/V, router. Add an assertion at trainer startup that counts trainable params and fails if the count is outside 60M–100M or if any trunk tensor is trainable.
2. **Wrap, never fork.** Build on stock `transformers` Gemma-4 classes by wrapping/hooking each `language_model.layers[i].mlp`. Do not vendor or patch the `transformers` package. The repo must load with `trust_remote_code` semantics: `modeling_cambia.py` + config + delta-only safetensors.
3. **Never materialize `U @ A_e @ Vᵀ`.** The d·d_f·r cost defeats the architecture. CI includes a memory/flops regression test that fails if any per-expert [d_f, d] matrix is constructed outside the test-only reference module.
4. **Eager reference first, kernels never (for now).** No Triton, no custom CUDA, no `torch.compile` requirement in the reference path. If eager throughput is a problem, report numbers and stop; do not start kernel work unprompted.
5. **No training run > 1B tokens until the §5 verification suite is green in CI.** No exceptions, including "quick tests."
6. **Text-only, LM-only.** Towers are loaded frozen and idle (or lazily skipped) — nothing multimodal in phase 1. No hardware/silicon code of any kind.
7. **Determinism and pinning.** Every run reproducible from its config file: seeds, dataset revisions (commit hashes), tokenizer revision, shard order, probe-set hash manifest. Pin exact versions in the lockfile.
8. **Ambiguity protocol.** `cambia_plan.md` §12 lists open pins with proposed defaults — use the proposed defaults, record each in `DECISIONS.md`, and flag them in your report. If you hit a genuine blocker or a contradiction between this brief and reality (e.g., a dataset repo that doesn't resolve, an architecture mismatch against the real Gemma-4 module structure), **stop and report**; do not improvise around it silently. Where this brief and your inspection of the actual checkpoint disagree, the checkpoint wins — report the discrepancy.

## 2. Environment

Single node, 8× H100-class (80 GB), Linux. Python ≥3.11, PyTorch ≥2.4, `transformers`, `datasets`, `accelerate`, `safetensors`, `lm-eval`, `pytest`, `ruff`. Use `uv` for env management. Weights: `google/gemma-4-E2B` (pretrained) and `google/gemma-4-E4B` for the teacher. Trunk in bf16 (~9 GB incl. PLE) fits per-GPU alongside activations; use **DDP** (trainable state is only ~82M — FSDP is unnecessary complexity; do not add it unless memory measurements force it, and report first). Logging: wandb (optional, config-gated) + JSONL always.

## 3. The forward pass, precisely

Per LM layer ℓ (35 layers), the trunk MLP is GeGLU: `y = down( gelu_tanh(gate(x)) * up(x) )`, with `gate, up: [d_f=6144, d=1536]`, `down: [d=1536, d_f=6144]`.

Trainable state per layer: `V_g, V_u ∈ R[d, r]`, `U_g, U_u ∈ R[d_f, r]`, `V_d ∈ R[d_f, r]`, `U_d ∈ R[d, r]` (r=16); A-tables `A_g, A_u, A_d ∈ R[E, r, r]` (E=2048); router params (§4). Suggested storage: one `nn.Parameter` of shape `[E, 3, r, r]` per layer (or `[L, E, 3, r, r]` global — your call, document it).

For hidden states `x [B, T, d]`, with router outputs `idx [B, T, 8]` (expert ids) and `g [B, T, 8]` (gates, softmax over the selected 8):

```
# once per token per layer (trunk + thin reads)
z_g0 = gate(x)                    # [B,T,d_f]   frozen
z_u0 = up(x)                      # [B,T,d_f]   frozen
t_g  = x @ V_g                    # [B,T,r]
t_u  = x @ V_u                    # [B,T,r]

# per selected expert (vectorized over k=8)
Ag   = A_g[idx]                   # [B,T,8,r,r]   gather
Au   = A_u[idx]
dg   = einsum('btkij,btj->btki', Ag, t_g) @ U_g.T   # [B,T,8,d_f]
du   = einsum('btkij,btj->btki', Au, t_u) @ U_u.T   # [B,T,8,d_f]
h    = gelu_tanh(z_g0[:,:,None] + dg) * (z_u0[:,:,None] + du)  # [B,T,8,d_f]

# gated accumulation + collapsed down path
hbar = einsum('btk,btkf->btf', g, h)                # [B,T,d_f]
t_d  = h @ V_d                                      # [B,T,8,r]
c    = einsum('btk,btki->bti', g,
       einsum('btkij,btkj->btki', A_d[idx], t_d))   # [B,T,r]
y    = down(hbar) + c @ U_d.T                       # [B,T,d]
```

Notes you must respect:

- The nonlinearity is per-expert; there is no shortcut that applies corrections after a single shared activation. The `[B,T,8,d_f]` tensor is the memory hot spot: use per-layer activation checkpointing, and if needed chunk over the k=8 axis. Measure and report peak memory at the pilot.
- `down(hbar)` + `c @ U_d.T` is mathematically equal to `Σ_k g_k · (down + U_d A_d V_dᵀ)(h_k)` — the collapse. The verification suite proves your implementation of it.
- Residual connections, norms, and everything outside the MLP are untouched trunk code paths.
- Zero-init A ⇒ `dg = du = 0` exactly and `c = 0` exactly; then `h_k` is identical across k and `hbar = (Σ_k g_k)·h`. Softmax gates sum to 1 only to ULP, so the end-to-end zero-A identity test (§5.4) asserts correction tensors are exactly zero and final logits match frozen Gemma within tight tolerance (fp32 atol ≤ 1e-5), not bitwise.

**Init:** A-tables zeros. U/V: PiSSA-style — top-r left/right singular vectors of the corresponding frozen matrix (`gate`, `up`, `down` respectively), computed once at model build, deterministic. (Covariance-based init is a later config option; stub the interface.)

## 4. Router (product-key, per layer)

- Query: `q = x @ W_qᵀ`, `W_q ∈ R[256, d]`, split `q1, q2 ∈ R[128]`.
- Sub-keys: `K1 ∈ R[32, 128]`, `K2 ∈ R[64, 128]` (E = 32 × 64 = 2048).
- Scores `s1 = q1 @ K1ᵀ [32]`, `s2 = q2 @ K2ᵀ [64]`. Candidate selection: top-8 of s1 × top-8 of s2 → 64 candidates with scores `s1[i] + s2[j]`; final top-8 over the 64; `idx = i*64 + j`; `g = softmax` over the 8 selected scores. (Approximate top-k; this is the standard PKM/PEER scheme — document the approximation.)
- **Balance machinery, both implemented and config-gated** (pilot decides): (a) BatchNorm on `q` before scoring (the PEER/PKM trick); (b) Switch-style aux loss computed over the 64-candidate softmax (probabilities treated as zero off-candidate — document the bias), plus per-sub-key-space balance terms. Router z-loss on the candidate logits.
- Variants behind the same interface: `hash` (fixed random balanced top-8 assignment per token id or per hidden-hash — deterministic, no params, gates uniform 1/8... use learned gates? No: fully fixed uniform gates; document) and `staged` (k-means-initialized keys, freeze-then-unfreeze schedule from config).
- Per-layer `W_q` default; shared-`W_q` config option stubbed.

## 5. Verification suite (pytest; CI-gating; adapted from plan §7)

Run anchors 1–2 on CPU with float64 and `torch.use_deterministic_algorithms(True)`.

1. **Exact algebra:** tiny integer tensors (d=6, d_f=8, r=2, E=4, N=2) through the collapsed schedule vs the fully materialized per-expert MoE, in exact integer arithmetic (int64 or `fractions`) — equal exactly. This is Claim 1's executable witness.
2. **Schedule equivalence:** the vectorized collapsed forward vs a plain Python loop-over-experts reference that performs the *same primitive ops in the same order* on the same dtypes — bit-identical in float64 on CPU. Construct the reference to genuinely share op order; if a specific op cannot be order-matched, decompose it (e.g., replace batched einsum with explicit matmuls) rather than relaxing to tolerance.
3. **Materialized-path tolerance:** collapsed forward vs `(W + U A Vᵀ)`-materialized per-expert MoE (test-only module) on a pinned random batch — relative error thresholds in fp32 and bf16, recorded in the test.
4. **Zero-A identity:** full Cambia pipeline at init vs frozen Gemma on real text: correction tensors exactly zero; logits `allclose` at tight tolerance; routing runs but must not perturb outputs.
5. **Single-batch overfit:** 32 sequences, loss → near-zero within a budgeted step count; plus gradient-flow check (every trainable tensor receives nonzero grad; every frozen tensor has `grad is None`).

Add: the no-materialization regression test (§1.3) and a checkpoint round-trip test (`save_pretrained → from_pretrained → identical logits`).

## 6. Teacher cache (`cache_teacher.py` — build early; it gates C1)

One forward pass of `gemma-4-E4B` (bf16) over the pinned, tokenized, packed primary stream. Store per position: top-128 logit **values (fp16)** + **indices (int32)**, sharded 1:1 with data shards, memory-mapped (raw binary + manifest with dtype/shape/hashes, or safetensors per shard). The dataloader joins cache to tokens by (shard, position) — build alignment checks into the loader (hash of token ids per shard stored in the cache manifest; mismatch = hard fail). KD loss: renormalize teacher top-128 to sum to 1; student side uses full-vocab log-softmax gathered at the 128 indices; KL with temperature T from config. Include a validation mode: recompute 100 random positions with the live teacher and assert cache agreement. Report measured cache build rate (tokens/s) and projected wall-clock for 100BT at the pilot.

## 7. Data pipeline

Streaming `datasets` over the repos in plan §3 at pinned revisions. Gemma tokenizer (pinned revision), pack to 4096 with document boundaries respected (standard concat-and-chunk; record the scheme). Deterministic 99:1 interleave of primary blend : QuixiMath by seeded schedule. Held-out shards per plan §3.2 excluded by manifest — write the manifest generator and check exclusions in CI with a bloom-filter or hash-set spot test. Probe-set builder: 4,096 stratified sequences, hashed manifest, committed. First deliverable of this module: a `data audit` command that resolves all eight repos, prints revision hashes, samples each, and re-counts a sample in Gemma tokens (plan pin #8) — run it and include output in your report.

## 8. Telemetry (`telemetry.py` — from step 0, not retrofitted)

On a cadence from config (default every 500 steps) over the pinned probe set: per-layer mean routing distribution π → `E_occ = exp(−Σ π ln π)`; **centered** gate-vector covariance participation ratio `R_route` (build the full [E, E] covariance offline on probe data — it's 2048², fine); Jaccard overlap of top-8 selections vs the previous telemetry checkpoint (churn); router entropy; per-source occupancy heatmap data (dumped as artifacts, plotted in `report/`). All metrics also written to JSONL for post-hoc analysis. These are health instruments — wire them so a run can be diagnosed from logs alone.

## 9. Training loop (`train.py`)

Config-driven (one YAML per arm, plan §5): model geometry (N, r, E), router variant, init, losses (λ_KD, α_lb, α_z, T), optimizer groups (A/bases at 3e-4, router at 1e-4; cosine to 10%; warmup 1B tokens), batch/microbatch/grad-accum, seed, data stream spec, telemetry cadence, checkpoint cadence. AdamW, bf16 autocast, grad clip 1.0. Checkpoints save **delta only** + optimizer state + data-stream position (resumable mid-stream — test resume determinism). Implement the arms as configs, not code forks: `cambia_primary.yaml`, `lora_control.yaml` (plain dense LoRA rank ≈102 on the same three matrices — reuse the injection machinery with E=1, N=1, learned single "expert", no router), `hash_router.yaml`, `staged.yaml`, sweep configs.

## 10. Eval (`eval/`)

Per-source held-out loss; capture ratio `C_gap = (Q_cambia − Q_E2B) / (Q_E4B − Q_E2B)` with bootstrap CIs and denominators reported (implement as a generic two-baseline comparator); lm-eval-harness glue for MMLU, ARC-C, HellaSwag, GSM8K, MATH subset, HumanEval at pinned harness version; worst-decile-by-dominant-expert slicing; serving benchmark (tokens/s, Cambia vs bare trunk, B ∈ {1,4,16,64}, one GPU). Routing-trace API: a generation flag that returns per-token per-layer selected experts + gates.

## 11. Build order (each stage = PR-sized, tests green before the next)

1. Repo scaffold, env lockfile, CI (`pytest` + `ruff`), config schema.
2. Trunk loader + freeze audit + weight-dump cross-check (assert shapes match plan §2.1 against the real checkpoint; report any mismatch).
3. `modeling_cambia.py` forward (§3) + verification anchors 1–4. **Gate.**
4. Router (§4) incl. hash/staged variants + router unit tests (balanced-assignment sanity, PK top-k correctness vs brute-force top-8-of-2048 on random inputs).
5. Losses (§6 KD-from-cache path with a mock cache; balance/z losses) + anchor 5 (single-batch overfit, small synthetic stream).
6. Data pipeline (§7) + data audit command. Teacher cache builder (§6) + live-teacher validation mode; benchmark on one shard.
7. Train loop (§9) + resume test + telemetry (§8) wired in; 100M-token smoke run on one GPU; report loss curve, occupancy, throughput, peak memory.
8. Eval module (§10); zero-A Cambia scores ≡ frozen-Gemma scores as an end-to-end eval test.
9. Pilot readiness report: everything in the acceptance checklist below, plus measured numbers.

## 12. Acceptance checklist (your final report answers each with evidence)

- [ ] All five anchors + no-materialization + round-trip + resume tests green in CI.
- [ ] Freeze audit: trainable-param count (exact number), zero trunk tensors trainable.
- [ ] Zero-A: max |Δlogit| vs frozen Gemma on 1K real tokens (number).
- [ ] Single-batch overfit curve (artifact).
- [ ] Data audit output: all 8 repos resolve, revisions pinned, Gemma-token recount sample.
- [ ] Teacher-cache rate (tokens/s) + projected 100BT wall-clock; cache/live agreement check passed.
- [ ] 100M-token smoke run: loss curve, E_occ / churn / entropy plots, tokens/s, peak GB.
- [ ] `DECISIONS.md` listing every §12-pin default adopted and every deviation from this brief, with one-line rationale each.
- [ ] `README.md`: how to run each arm from its config in one command.

Do not proceed past a gate with failing tests. Do not "fix" a failing anchor by loosening its tolerance — a failing anchor means the math is wrong, and in this architecture the math being provably right is the whole point.
