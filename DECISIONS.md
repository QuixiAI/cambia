# DECISIONS.md — running log of pins adopted and deviations

Per the ambiguity protocol (brief §1.8): every plan-§12 pin adopted at its proposed
default, and every deviation from the brief, with a one-line rationale. Newest last.

1. **2026-08-13 · Repo layout.** Plan §8's flat tree is realized as an installable
   package `cambia/` (with `cambia/eval/` as a subpackage) plus `configs/`, `tests/`,
   `report/` at the repo root. Added `cambia/config.py` (stage-1 config schema) and
   `cambia/data.py` (a home for brief §7), which the plan tree implies but does not
   name. The flat `modeling_cambia.py`-at-checkpoint-root form is a release-packaging
   step, not a repo-layout constraint.

2. **2026-08-13 · First training platform is Apple silicon (user directive).** The
   first run trains on Metal (torch MPS device), superseding brief §2's 8×H100/DDP
   assumption for that run; HIP/ROCm kernels come later. Structure follows AUM
   (`~/AUM/kernels`): `cambia/kernels/{metal,hip}` are reserved self-contained backend
   subpackages whose ImportError means "unavailable"; the eager reference path is the
   permanent oracle (plan §7) and the only implemented backend. No kernel work until
   pilot numbers demand it (brief §1.4 stands).

3. **2026-08-13 · Toolchain.** Python pinned 3.11 (brief floor); `uv`-managed with a
   committed universal lockfile (macOS + Linux only); torch from default PyPI wheels
   (mac arm64 wheels are MPS-capable; Linux default wheels serve the CUDA node).

4. **2026-08-13 · CI runs on a macos-15 arm64 runner.** Matches the first-run platform
   and avoids the multi-GB CUDA-bundled Linux torch wheel. Add a Linux job when a
   Linux target (HIP or H100) becomes real.

5. **2026-08-13 · Plan-§12 pins adopted at proposed defaults** (visible in
   `configs/*.yaml`): QuixiMath at 1% (pin 1); router query dim 256, per-layer W_q,
   router counted toward the LoRA budget match → LoRA rank 102 (pin 2); λ_KD = 0.9
   (pin 3); teacher = E4B with top-128 cache (pin 4); seq len 4096 (pin 5); softmax
   gates over the selected 8 (pin 6); arm 5 (per-expert bases) deferred to the pin-7
   decision — see #8; dataset/tokenizer revisions still `main` placeholders until the
   C0 hash-pinning pass (pin 8).

6. **2026-08-13 · global_batch_tokens = 3,997,696 (976 × 4096)**, not a round 4M: the
   schema enforces packed-batch divisibility by seq_len; plan §4.3 says "~4M".

7. **2026-08-13 · Router param count: 14,192,640, not the plan table's ≈14,050,000.**
   Plan §2.2's router row says "2×32 sub-keys" but the scheme is 32×64 (plan §2.2
   bullet, brief §4), i.e. 96 keys × 128 dims per layer. Following the scheme, total
   trainable ≈ 82.15M — the plan's ≈82.0M headline stands. Flagged per brief §1.8.

8. **2026-08-13 · No config shipped for arm 5 (per-expert bases).** At E=2048, r=16,
   per-expert U/V is ~26B params — the arm cannot be budget-matched as literally
   described; its geometry needs its own pin (plan §12.7 already defers the arm's
   scheduling). Config lands when the pin resolves.

9. **2026-08-13 · Optimizer details the brief leaves open:** AdamW betas at torch
   defaults, weight_decay 0.0 on adapters/router (LoRA-family convention);
   pilot-tunable via config.

10. **2026-08-13 · Logging:** JSONL always on (brief §2); wandb behind the `wandb`
    optional dependency extra and `run.wandb_enabled` config gate.

## Amendment 1 (2026-08-13)

11. **2026-08-13 · Amendment 1 adopted; stage 1 committed as accepted** (`dac5819`).

12. **2026-08-13 · Router count verdict:** 14,192,640 adopted (amendment §1.1). The
    stage-2 freeze audit will report the *exact live* trainable count of the active
    router variant (incl. BatchNorm affine when that balance path is on), with the
    estimator as the expected value, not the reported one.

13. **2026-08-13 · Dense-LoRA control rank re-derived: r=101** (was 102). Exact totals:
    control 82,517,505 vs primary 82,145,280 → +0.45%, within the 2% band; r=102 would
    be +1.46% and r=100 −0.55%. 101 minimizes |Δ|. Tests pin both totals.

14. **2026-08-13 · Arm 5 replaced by the basis-family ladder** (amendment §1.2):
    G_b ∈ {4, 8} via `model.basis_families`; family = i // (32/G_b), router untouched.
    Cost over shared bases: +38,707,200 (G_b=4) / +90,316,800 (G_b=8) — matches the
    amendment's +38.7M/+90.3M. Compares at **matched data, not matched params**; said
    in the configs (`configs/sweeps/gb{4,8}.yaml`) and here.

15. **2026-08-13 · Platform contract** (amendment §2): one Apple-silicon machine,
    128 GB unified; all compute on MPS; `cpu` removed from the device enum; no DDP;
    `PYTORCH_ENABLE_MPS_FALLBACK` refused at trainer startup; `run.trunk_dtype` fp32
    fallback flag added. The MPS-only tensor fixture lands with the anchors (stage 3).

16. **2026-08-13 · Config overlays** (amendment §4): arm files carry science; profile
    overlays carry machinery, restricted to `OVERLAY_ALLOWED_KEYS` (device, backend,
    precision, trunk_dtype, microbatch, token_budget_cap, cadences, wandb, kd.mode /
    teacher_quant / cache_dir) — enforced in `apply_profile`, tested. Shipped
    `profiles/metal_pilot.yaml` (online KD, 2B cap) and `profiles/cuda_node.yaml` stub.

17. **2026-08-13 · KD modes** (amendment §4): new `kd` config section. `mode: cache`
    is the schema default (brief §6 semantics; CUDA-phase default), Metal pilot
    overlays `online`. The online path and the cache-agreement check are one
    comparison. `kd.tail_mode` pinned `renormalize` in every arm file (the brief-§6
    top-k renormalization; maps to tk_torch `kd_kl_topk.tail_mode`). `teacher_quant`
    off until the logged 100-position spot-check gate passes.

18. **2026-08-13 · Anchor redesign accepted** (amendment §3, lands stage 3): anchor 1
    int64 exact-equality on mps; anchor 2 fp32 bitwise with decompose-first, per-op ULP
    bounds only as documented exceptions; Kahan-summed fp32 reference as the precision
    referee; anchors 3-5 on mps.

19. **2026-08-13 · QuixiCore-Metal integration registered** (amendment §5): `tk_torch`
    (local source `~/QuixiCore/QuixiCore-Metal`) is a dependency of `kernels/metal`;
    thin autograd.Function wrappers, one op per PR, gradcheck-vs-eager parity at pinned
    tolerances; ops default-off until green. Adoption order: KD/CE losses → fused
    AdamW → GeGLU/RMSNorm → attention bwd chain → quantized teacher +
    lm_head_candidates → MoE grouped GEMMs (control arms only). Pre-adoption pins:
    GeGLU variant parity test vs gelu_pytorch_tanh; RoPE backward handled in-wrapper or
    kept eager, tested. Kernel-parity suite is a LOCAL gate (`make verify`); CI runs
    eager-only. No product-key router kernel — composed from matmuls + topk.

20. **2026-08-13 · Base model switched to `unsloth/gemma-4-E2B-it`** (user directive:
    ungated). Two deltas vs plan §2.1, flagged per the reality-wins rule: (a) mirror
    repo rather than `google/gemma-4-E2B`; (b) **instruction-tuned variant** where the
    plan specified pretrained-not-`-it`. Open question for the user: the teacher is
    still `google/gemma-4-E4B`, which is presumably gated the same way and is a *base*
    variant — a base-teacher/-it-student pair muddies the E2B→E4B capture ratio.
    Candidate resolution: `unsloth/gemma-4-E4B-it` if it resolves. Needs a pin before
    stage 6 (teacher path) — stage 2 only needs the student trunk.

21. **2026-08-13 · Fused Cambia layer registered on the authoring queue, NOT started**
    (amendment §6): fused modulated-MLP (trunk GEMMs + V^T reads + gathered r×r mixes +
    U injections + per-lane GeGLU + gated accumulation + collapsed down path), lane
    tensor never in global memory; forward-only first inside activation-checkpoint
    recompute. Gate: stage-7 smoke profile + explicit user go.

## Amendment 2 (2026-08-13)

22. **2026-08-13 · Amendment 2 adopted; DECISIONS #20 CLOSED.** Pair pinned:
    student `unsloth/gemma-4-E2B-it` @ d36bdd38, teacher `unsloth/gemma-4-E4B-it`
    @ 4e22d7e5 (mixed base/it pairing rejected). Rationale (user directive): the
    deliverable is a practical assistant artifact, and the core science (C-2/3/4/6)
    compares arms sharing one trunk — the variant cancels within-program; C-5 is
    handled by the repurposed denominator pre-check. Erasure-risk analysis recorded
    and downgraded to a tested prediction: frozen storage + rank-16 PiSSA hypothesis
    class + routing quarantine ⇒ behavior shift possible, elimination not
    (PREDICTIONS.md P-1).

23. **2026-08-13 · Denominator pre-check repurposed** (amendment 2 §2): pair health
    check, mandatory before any KD run. Statistics implemented and tested now
    (`cambia/eval/precheck.py: gap_with_ci`); model/data wiring lands with stage 6,
    which precedes the first KD-bearing run, so the gate holds. Memo template:
    `report/denominator_precheck_memo.md`.

24. **2026-08-13 · Instruct stream component** (amendment 2 §3.1): schema fields
    `data.instruct_dataset/instruct_revision/instruct_fraction` added; validation
    fails loudly when fraction > 0 with no dataset. OPEN USER PIN: the dataset name
    (dolphin-class expected); configs ship fraction 0.0 until it pins, target
    0.05-0.10. Rationale recorded: population, not protection — deployment inputs
    live in the chat region of hidden space and those experts should be trained by
    chat-shaped gradients; secondarily fattens the -it denominator where it lives.

25. **2026-08-13 · Loss convention pinned in config** (amendment 2 §3.2/§3.3):
    `losses.kd_positions: all` (validation-enforced pin; teacher predictions are
    well-defined on prompts) and `losses.ce_mask: assistant_on_chat` (CE masked to
    assistant tokens on chat rows, unmasked on raw rows; masking gets a dedicated
    test when the collator lands, stage 6). λ_KD = 0.9 reaffirmed, second rationale
    on record: the -it teacher anchors chat behavior on every token — KD pulls toward
    "what a larger chat model predicts here," not raw-web MLE.

26. **2026-08-13 · Thinking mode OFF for all phase-1 training and eval**
    (amendment 2 §3.4): `data.thinking_mode` pinned false with validation teeth (a
    config cannot turn it on). Post-training endpoint spot-check registered in the
    eval plan (zero-A guarantees it at init; verify the finished artifact).

27. **2026-08-13 · PREDICTIONS.md created** (amendment 2 §4): P-1 quarantine, P-2
    capture (reviewer range 0.2-0.5 broad / +15-30 GSM8K-class; USER SLOT OPEN),
    P-3 learning speed = new claim C-6 with comparator (b) as the cuda-only deferred
    stub `configs/deferred/upcycle_control.yaml` (excluded from schema validation);
    teacher-upgrade arm registered as future work. Eval module owns the adjudication
    tables.

28. **2026-08-13 · Revision pinning executed** (amendment 2 §5): commit hashes
    resolved and pinned for both model repos and all eight dataset repos — in the arm
    configs (base/tokenizer/teacher/primary/supplement) and in
    `configs/manifests/revisions.json` (all repos, incl. the five held-out-only
    sets). Per-tensor hash manifest + google-origin spot-comparison: stage-2 loader
    work, recorded when run.

29. **2026-08-13 · Stage-2 trunk audit run and green** (findings, checkpoint wins):
    (a) **head_dim is heterogeneous** — layers 4,9,14,19,24,29,34 (every 5th) use 512,
    the rest 256; plan §2.1's uniform "head_dim 256" is wrong for 7/35 layers. FFN
    geometry is uniform (d_ff 6144 everywhere), so adapter shapes are UNAFFECTED;
    the finding matters only to future attention-side kernels / KV-cache sizing.
    transformers 5 surfaces this via per-layer configs (heterogeneity API), which
    verify_geometry now resolves. (b) **google origins are NOT gated** (amendment 2
    §7's expectation didn't hold; they're openly reachable, single-file layout);
    spot byte-comparison vs `google/gemma-4-E2B-it`: **8/8 tensors match** — the
    unsloth mirror is byte-identical on the sample; drift question closed.
    (c) Freeze audit exact: trainable = 0, total = 5,104,297,504
    (language_model 4,628,569,344 · audio_tower 304,824,608 · vision_tower
    167,364,608 · embed_audio 2,359,296 · embed_vision 1,179,648).
    (d) Per-tensor sha256 manifest committed: 2,011 tensors,
    `configs/manifests/trunk_tensors.json`.
