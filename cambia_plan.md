# Cambia — Phase-1 Training Plan

**Artifact:** `cambia-2b-e2048-n8r16`
**Status:** v0.1 draft for C0 sign-off · Owner: TBD
**Companion:** Program Spec v1.0 (`hw_moe.md`). This plan implements **Part II only**, re-scoped per the phase split: pure weight training and inference on GPUs with PyTorch. No ROM, no RTL, no cycle models. Part I (silicon) is phase 2 and inherits its geometry from whatever this program validates (§22 closing loop of the spec).

---

## 0. Summary

We graft **2048 virtual experts** onto a frozen **google/gemma-4-E2B** trunk. Each expert is a set of rank-16 cores `A_e ∈ ℝ^{16×16}` (one per FFN matrix per layer) acting through shared per-layer bases `(U, V)`; a learned product-key router selects top-8 per token per layer. Every trunk weight — LM, attention, embeddings, PLE, vision tower, audio tower — stays frozen. Trainable state is ~82M parameters (~4% of the 2B-effective trunk), trained by distillation from **gemma-4-E4B** plus LM loss on a pinned ~100BT text mix. The deliverable is a delta checkpoint + reference inference code, released as `cambia-2b-e2048-n8r16` with `base_model: google/gemma-4-E2B`.

The scientific question, isolated by the frozen trunk: **at fixed stored knowledge, how much quality does conditional computation buy over an equal budget of unconditional trainable parameters?** The product question: does a frozen public trunk + a 82M distributable delta close a useful fraction of the E2B→E4B gap at E2B serving cost?

Model card first line: *Cambia — a frozen Gemma trunk and 2048 virtual experts. The trunk stays; cambia.*

---

## 1. Claims under test

- **C-1 (mechanism, settled):** The modulated form `W_e = W0 + U·A_e·Vᵀ` executes as one dense trunk pass plus thin corrections, exactly. Enforced by CI (§7), not experiment.
- **C-2 (conditionality):** At matched trainable-parameter budget on a frozen trunk, routed rank-16 modulation beats a single dense LoRA. Measured by the Cambia-vs-LoRA gap (§5, §6).
- **C-3 (router intelligence):** A learned router beats a fixed random balanced partition at this granularity. Measured by the Cambia-vs-hash gap.
- **C-4 (design law):** At fixed active budget `N·r`, quality varies with the `(N, r)` split, and gain rises with `log E`. Measured by the sweeps.
- **C-5 (capture):** Cambia closes a significant fraction of the E2B→E4B quality gap. Measured by the capture ratio (§6).

---

## 2. Model definition

### 2.1 Trunk (frozen, verified against the weight dump)

| Item | Value |
|---|---|
| Base | `google/gemma-4-E2B` (pretrained variant, not `-it`) |
| LM geometry | d=1536, L=35, d_f=6144, GeGLU, GQA 8Q:1KV @ head_dim 256 |
| Vocab | 262,144 |
| Context | 128K native (phase-1 training at 4K; see §4.6) |
| Frozen extras | PLE table [262144, 8960], vision tower, audio tower, all norms/scalars |

Phase 1 is **text-only**. Towers stay loaded-but-idle in the reference implementation; a multimodal arm is registered as future work (§11).

### 2.2 Trainable state (per the collapse parameterization)

For each LM layer ℓ and each FFN matrix m ∈ {gate, up, down}: `W_{m} → W_{m} + U_{m,ℓ} · A_{m,e,ℓ} · V_{m,ℓ}ᵀ`, summed over the token's selected experts with router gates.

| Component | Shape | Params |
|---|---|---|
| A-table | [E=2048, L=35, 3, r=16, r=16] | 55,050,240 |
| Bases U, V | per layer: 3 × (6144 + 1536) × 16 | 12,902,400 |
| Router (product-key) | query proj 1536→256 per layer + 2×32 sub-keys ×128 | ≈ 14,050,000 |
| **Total** | | **≈ 82.0M (~4.1% of trunk)** |

- **A init:** zero. At step 0 Cambia ≡ Gemma exactly (CI-enforced identity, §7).
- **U/V init:** PiSSA-style — top-r singular directions of the corresponding frozen Gemma matrix. Ablation: eigenvectors of activation covariances from a trace pass (spec S1/S2 machinery, repurposed).
- **Router:** product keys 32×64 (=2048); query split in halves, top-8 by summed sub-key scores; gates = softmax over the selected 8. Chosen over a linear router both for cost (a linear E=2048 router would be ~110M MACs/token — larger than the FFN trunk's own per-layer cost is small against) and to keep router capacity from confounding C-2/C-4.
- No shared expert (Gemma E2B has none); G_t = G_b = 1 in spec terms.

---

## 3. Data

### 3.1 Sources (as provided)

| Dataset | Role |
|---|---|
| `HuggingFaceFW/finepdfs_edu_50BT-dclm_30BT-fineweb_edu_20BT-shuffled` | **Primary training stream** (pre-blended, 100BT) |
| `HuggingFaceFW/finepdfs_50BT-dclm_30BT-fineweb_edu_20BT-shuffled` | Data-mix ablation arm (30BT budget) |
| `QuixiAI/QuixiMath-1B` | Math supplement, interleaved into the primary stream at **1%** (~1 epoch over the run) |
| `HuggingFaceFW/dclm_100BT-shuffled` | Held-out eval slices + reserve |
| `HuggingFaceFW/finepdfs_100BT-shuffled` | Held-out eval slices + reserve |
| `HuggingFaceFW/finepdfs_edu_100BT-shuffled` | Held-out eval slices + reserve |
| `HuggingFaceFW/fineweb_100BT-shuffled` | Held-out eval slices + reserve |
| `HuggingFaceFW/fineweb_edu_100BT-shuffled` | Held-out eval slices + reserve |

### 3.2 Policy

- **Held-out:** a fixed set of shards per source (~200M tokens each) excluded from all training streams forever; per-source eval loss is a first-class metric. QuixiMath keeps its own eval split.
- **Probe set:** 4,096 sequences, stratified across all sources, pinned at C0 with a hash manifest. Used for routing telemetry (churn/Jaccard, E_occ, R_route) at fixed inputs across all arms and checkpoints.
- **Token accounting:** "BT" counts are provider tokenization; Gemma-262K token counts will differ. C0 re-counts the primary stream under the Gemma tokenizer and the budget below is defined in **Gemma tokens**.
- **Determinism:** streams pinned by (dataset revision, shard order, seed); the pre-shuffled variants make sequential streaming reproducible.

---

## 4. Training procedure

### 4.1 Objective

`L = λ_KD · KL(teacher_topk ‖ student, T) + (1 − λ_KD) · CE(data) + α_lb · L_balance + α_z · L_router_z`

- **Teacher:** `gemma-4-E4B` (same tokenizer). 12B registered as a stronger-teacher ablation, not phase-1 default.
- **Teacher cache (build first — the long pole):** one E4B forward over the pinned primary stream storing top-128 logit values + indices per position, memory-mapped, joined by the dataloader. Amortizes over every arm and seed.
- λ_KD sweep {0.5, 0.9} in the pilot; T = 1 default.

### 4.2 Router training

- **Joint from step 0** (primary): experts and router co-train; symmetry breaks via router init + load-balance loss during the zero-A window.
- α_lb swept {1e-2, 1e-3} — published coefficients were tuned for far coarser sparsity than top-8-of-2048; do not inherit them blindly. α_z = 1e-3.
- **Staged arm (ablation):** router keys initialized from k-means (2048 clusters) of per-layer trunk hidden states on the probe corpus; router frozen for the first 2B tokens, then joint.

### 4.3 Optimizer & schedule (pilot-tunable)

AdamW on trainable params only; LR 3e-4 (A-table/bases), router at 1e-4 (partition moves slower than specialization); cosine to 10%; warmup 1B tokens; global batch ~4M tokens; bf16; FSDP/accelerate stock.

### 4.4 Efficiency posture

Naive eager forward (gather 8 cores → einsum → inject) is the reference and is fast enough to train at r=16. Triton/SGMV grouped kernels are an **optional** fast path, never a blocker. Optimizer state covers 82M params only; trunk may be held in bf16 (int4-trunk QLoRA-style arm registered, not default).

### 4.5 Telemetry (built in from step 0)

Logged every N steps on the pinned probe set: per-layer **E_occ** (from mean routing π), **centered R_route** (participation ratio of gate-vector covariance — centered mode, per spec §8), **Jaccard churn** of top-8 selections vs previous checkpoint, per-source expert-occupancy heatmaps, router entropy, load-balance violation. The churn curve is the training-health instrument; a decay-and-plateau shape is the expected signature of router/expert co-convergence.

### 4.6 Sequence length

4,096, packed. Post-training diagnostic (inference-only): routing-shift vs context position on long documents at 32K–128K, since corrections are pointwise but routing inputs are context-dependent.

---

## 5. Arms

| # | Arm | What it isolates | Budget |
|---|---|---|---|
| 1 | **Cambia primary** (E=2048, N=8, r=16, joint) | the model | 100BT × **3 seeds** |
| 2 | **Dense-LoRA control**, rank ≈ 102 (matched to ~82M trainable incl. router; pin at C0) | conditionality (C-2) | 100BT × 3 seeds |
| 3 | **Hash-router control** (fixed random balanced top-8, A-table trains) | router intelligence (C-3) | 100BT × 1 seed |
| 4 | Staged init (k-means keys, router frozen 2B tokens) | curriculum question | 30BT |
| 5 | Per-expert-basis control (each expert own U_e, V_e; Tier-1 form) | shared-basis constraint (spec A1b) | 30BT |
| 6 | Design-law sweep: (16,8), (4,32) at N·r=128 | C-4a | 30BT each |
| 7 | E-sweep: E ∈ {256, 16384} at (8,16) | C-4b | 30BT each |
| 8 | Data-mix ablation (non-edu blend) | mix sensitivity | 30BT |

Baselines requiring no training: frozen E2B (floor) and E4B teacher (ceiling). Sweep arms compare at matched 30BT against a 30BT checkpoint of the primary.

---

## 6. Evaluation

- **Capture ratio (primary metric, G_MoE discipline inherited from spec §12):**
  `C_gap = (Q(cambia) − Q(E2B)) / (Q(E4B) − Q(E2B))`
  reported per eval with the denominator shown, bootstrap CIs, and gating only on evals where the denominator is statistically significant.
- **Per-source held-out loss** on all five component datasets + QuixiMath eval split.
- **Benchmarks** (lm-eval-harness, pinned versions): MMLU, ARC-C, HellaSwag, GSM8K, MATH subset, HumanEval. Math evals are first-class given the QuixiMath supplement.
- **Tail metric:** worst-decile eval slices keyed by dominant routed expert; no severe collapse permitted (spec §12 discipline).
- **Routing analyses:** occupancy heatmaps by source/domain, expert specialization case studies via the routing-trace API, R_func-style sketch of functional corrections (spec S8 tap, software form) — with any "rank oversized" claim requiring an r-reduction probe.
- **Serving demo (replaces P1a/P1b for phase 1):** tokens/s of collapsed Cambia vs bare trunk on one GPU at B ∈ {1, 4, 16, 64}; the claim is *dense-cost serving*, not traffic reduction.

---

## 7. Verification contract (CI; adapted from spec §14 — must be green before any run > 1B tokens)

1. **Exact-algebra anchor:** collapse identity on small rational matrices in exact arithmetic.
2. **Schedule-equivalence anchor:** collapsed forward vs naive per-expert reference, same op order — bit-identical.
3. **Materialized-path anchor:** vs `(W0 + U A Vᵀ)x` materialized — ULP/relative tolerance in fp32/bf16 on the pinned probe batch.
4. **Zero-A identity:** at init, Cambia logits ≡ frozen Gemma logits exactly, full pipeline.
5. **Single-batch overfit:** loss → ~0 on one batch before touching the corpus.

---

## 8. Codebase (four artifacts; special where the thesis lives, boring everywhere else)

```
cambia/
  modeling_cambia.py      # HF-compatible wrapper over stock Gemma-4; PEFT-style
                          # save/from_pretrained; delta-only safetensors;
                          # optional routing-trace generation output
  router.py               # product-key router; hash-router + staged variants
  losses.py               # KD-from-cache, load-balance, z-loss
  telemetry.py            # E_occ, centered R_route, Jaccard churn, heatmaps
  cache_teacher.py        # E4B top-128 logit cache builder (build FIRST)
  train.py                # accelerate/FSDP loop; config-driven arms (§5)
  configs/                # arm × (N,r,E) × init × losses × data, one file per run
  tests/                  # §7 anchors as pytest; CI-gating
  eval/                   # per-source PPL, capture ratio w/ CIs, harness glue,
                          # routing analyses, serving benchmark
  report/                 # figures, memos, C-gate readouts
```

No custom CUDA required to *run* a Cambia checkpoint — the reference path is eager PyTorch on stock HF classes. This is also phase 2's golden model.

---

## 9. Milestones

| M | Content | Exit |
|---|---|---|
| **C0** | Pins resolved (§12); datasets re-counted in Gemma tokens; probe set + held-out shards hashed; repo scaffolded | plan signed |
| **C0.5 (pilot)** | CI anchors green; zero-A identity; single-batch overfit; throughput benchmark; teacher-cache rate measured; λ_KD / α_lb / LR pilot on 1–2B tokens | schedule freeze |
| **C1** | Teacher cache complete over primary stream; controls (arms 2–3) launched | cache validated vs live-teacher spot checks |
| **C2** | Primary 3-seed run + controls complete | first capture-ratio read with CIs |
| **C3** | Sweeps + ablations (arms 4–8) | design-law and E-slope figures |
| **C4** | Full eval matrix; routing analyses; serving demo; release of `cambia-2b-e2048-n8r16` (delta + card + reference code) | program memo; phase-2 geometry recommendation |

**Budget sketch** (single 8×H100-class node, order-of-magnitude): teacher cache ≈ one E4B forward over 100BT ≈ 2–3 days; each 100BT student run ≈ 2–3 days; 30BT arms ≈ <1 day each. Whole program ≈ **3–5 node-weeks**. Seeds and sweeps are where the surplus cheapness (vs. product-scale training) is deliberately spent on rigor.

---

## 10. Outcome map

| Result | Interpretation | Next move |
|---|---|---|
| Cambia > LoRA (CI-significant), hash gap large | conditionality and routing both pay | scale E; phase-2 geometry from sweep winner |
| Cambia > LoRA, hash gap ≈ 0 | codebook does the work; router is plumbing | simplify router; still a positive result (and easier silicon) |
| Cambia ≈ LoRA everywhere incl. sweeps | conditionality doesn't pay at this trunk/budget | negative result, documented honestly; revisit at larger trunk or larger E before abandoning |
| Router collapse despite α_lb sweep | joint training insufficient at this granularity | staged arm becomes primary; report the curriculum finding |
| Gains vanish out-of-mix or in worst-decile | overfit to mix / expert monoculture | mix rebalance; tail-weighted training |

Kill criteria for any run: CI anchor regression (halt, it's a bug), NaN/divergence unrecovered by standard measures, occupancy < 25% of E sustained after 5B tokens under both α_lb settings.

---

## 11. Explicitly out of scope for phase 1

Hardware anything (ROM, ε_thin gates, ρ_latency, ABFT). Trunk training (a trainable-trunk arm is registered for later). Multimodal training data (towers stay frozen and idle). MoE-donor conversion arms (spec V0/V1) — parked until the Gemma-4-26B-A4B donor question is picked up. Long-context training. Quantized release (int4 factor arm registered, not default).

---

## 12. Open pins for C0

1. Confirm primary mix = edu blend + QuixiMath at 1% (vs 2–3%).
2. Router query dim (256 default) and per-layer vs shared query projection; final trainable count → LoRA control rank (≈102 if router counts toward the match — proposal: it does).
3. λ_KD default (0.9 proposed — overtrained trunks move little under raw CE).
4. Teacher = E4B (proposed) vs 12B; top-128 vs top-64 cache.
5. Seq len 4096 (proposed) vs 8192.
6. Gate normalization: softmax over selected 8 (proposed) vs sigmoid-and-normalize.
7. Whether arm 5 (per-expert bases) runs at C3 or is deferred — it is the spec's A1b gate and phase 2 will ask for it.
8. Dataset revisions pinned by commit hash; verify all eight repos resolve as named.
