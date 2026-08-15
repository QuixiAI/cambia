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

30. **2026-08-13 · CORRECTION to #29 + double-wide-MLP finding (stage-3 inspection).**
    #29's "FFN geometry is uniform, adapter shapes UNAFFECTED" was WRONG — the config
    attribute (intermediate_size=6144) masks a computed width: `use_double_wide_mlp=
    True` with `num_kv_shared_layers=20` means **layers 15-34 run d_ff=12288**
    (confirmed against actual gate_proj shapes in the tensor manifest: 15 layers at
    [6144,1536], 20 at [12288,1536]). verify_geometry now computes effective per-layer
    widths. Repricing (reality wins over plan §2.2 and over amendment figures):
    bases 18,800,640 (was 12,902,400); **primary total 88,043,520** (~88.0M, plan
    said ≈82M; still inside the 60-100M audit band); **LoRA control rank 74** (was
    101): 87,527,940, -0.59% vs primary (r=75 → +0.77%); G_b ladder deltas
    +56,401,920 (G_b=4) / +131,604,480 (G_b=8) (amendment 2's +38.7M/+90.3M used plan
    widths). Schema gains `model.n_wide_layers` (=20). Also confirmed:
    enable_moe_block=False (E2B dense — plan right), hidden_activation=
    gelu_pytorch_tanh (no activation sparsity), final_logit_softcapping=30.0,
    hidden_size_per_layer_input=256 (PLE, frozen). Adapter code reads d_f from the
    live layer weights, so per-layer width is structural, not special-cased.

31. **2026-08-13 · Stage-3 numerics decisions** (anchors 1-4 on mps, amendment 1 §3):
    (a) **Production schedule is a k-loop** — vectorized over batch/tokens,
    sequential over the k=top_k experts. Avoids the [B,T,k,d_f] hot spot entirely
    and makes per-k op order explicit for anchor 2. (b) **Anchor 1** runs int64 on
    mps via `exact_mm` (broadcast-multiply + sum): MPS has no integer GEMM, and
    integer arithmetic is exact under any summation order, so the anchor's strength
    is unchanged. Identity activation per amendment (the algebra is linear).
    (c) **Anchor 2 is BITWISE green** after two findings: MPS GEMM tiling differs by
    batch-M, so the trunk projections cannot be bit-matched row-wise — the reference
    SHARES those calls (they are schedule-invariant: outside the expert loop in both
    forms); and a matmul against a transpose-VIEW dispatches a transB kernel whose
    vector/batch reduction orders differ (measured 2.4e-7) — production uses
    `.T.contiguous()`, after which every correction-path op is bitwise stable. No
    ULP exceptions needed. (d) **torch.linalg.svd silently falls back to CPU on MPS**
    (torch-internal, bypasses the env guard) — rejected per the platform contract.
    PiSSA init is now subspace iteration + Newton-Schulz orthonormalization: matmuls
    only, MPS-native, deterministic under the seeded device RNG. It yields an
    orthonormal BASIS of the top-r subspaces rather than the singular vectors —
    functionally equivalent here since U A V^T is invariant to in-subspace rotations,
    which A absorbs. No singular-value scaling (the scale is A's to learn). The
    whole suite now turns any "will fall back to run on the CPU" warning into a
    failure (pyproject filterwarnings). (e) **A-table layout**: one [E, 3, r, r]
    parameter per layer (gate/up/down order) — single optimizer tensor, single
    gather storage. (f) The mps_guard fixture wraps the torch factory functions and
    fails anchors that create non-scalar tensors off-device; model-loading tests
    assert parameter placement post-hoc instead (creation transits CPU inside
    transformers loaders). (g) Anchor 4 asserts BITWISE logit equality (stronger
    than the plan's allclose): uniform 1/k hash gates with k a power of two make the
    zero-A gated accumulation exact in floating point.

32. **2026-08-13 · Gated k-accumulation is a pairwise tree, not a sequential sum.**
    The real-checkpoint anchor 4 caught it: sequential partial sums of the k=8
    uniform-gated lanes hit non-power-of-two multiples (3h/8, 5h/8, 7h/8) that round
    in bf16 — 3e-2 per layer at zero-A, compounding to ~9 in the logits over 35
    layers. (The tiny CI test had masked it: k=2 never leaves powers of two — CI now
    runs k=8.) `pairwise_push/drain` (binary-counter tree, ceil(log2 k)+1 lanes of
    memory) makes every combine a sum of equal-provenance terms: zero-A identity is
    exact again for uniform gates at power-of-two k, and the accumulation is
    better-conditioned for real softmax gates. Anchor 2's loop reference mirrors the
    same tree order and stays bitwise.

33. **2026-08-13 · Stage-4 router decisions and platform findings:**
    (a) **Product-key selection is EXACT for c >= k**, not approximate: the true
    top-k of the separable sum s1[i]+s2[j] must have both halves in their per-space
    top-k, so the c*c candidate grid provably contains it — tested as equality
    against brute-force top-8-of-2048. Genuinely approximate only when c < k (the
    nr16x8 arm's regime); brief §4's "approximate" language applies there.
    (b) **Router-dtype invariant:** every router returns fp32 gates; the collapsed
    forward accumulates gated lanes in fp32 (type promotion) and casts once after
    the pairwise drain. Softmax gates sum to 1 within fp32 ulp (~1e-7), far inside
    bf16 spacing, so the cast-back keeps the zero-A identity BITWISE on the bf16
    trunk even for the softmax-gates form (asserted by the product-key local gate).
    (c) **MPS int64 modulo is broken above 2^32** (measured: 96% of hash tokens
    collapsed into one bucket; CPU disagrees on identical inputs). HashRouter keeps
    all hash arithmetic below 2^31 (int32 multiply wraps correctly; remainder before
    the sum). (d) **index_add_ float atomics are run-to-run nondeterministic on
    MPS**: k-means cluster sums use chunked one-hot GEMMs instead; integer bincount
    is order-invariant and stays. k-means init is farthest-point (deterministic
    given the seeded first pick, robust to split-cluster local optima).
    (e) **Staged k-means factorized through the product structure**: n1 clusters of
    q1 and n2 of q2 (2048 unstructured clusters would ignore the i*n2+j key
    factorization). Freeze/unfreeze methods on the router; the token schedule is
    trainer logic (stage 7). (f) sigmoid_norm gates implemented (plan §12.6 keeps
    softmax as default); shared W_q remains a stubbed option that raises.

34. **2026-08-13 · Stage-5 loss decisions and the anchor-5 finding:**
    (a) **KD (renormalize)**: teacher top-K values softmaxed at T (renormalization
    built into the softmax); student side full-vocab log-softmax gathered at the K
    indices, deliberately un-renormalized (brief §6); T^2 gradient-scale factor
    (no-op at the pinned T=1). Analytic identity used as its test: with teacher ==
    student, KD = -log(student mass on top-K) — 0 exactly at full coverage.
    tail_mode="tail" raises until the cache format can carry the teacher logsumexp.
    (b) **Logits discipline implemented**: chunked_lm_losses computes logits from
    final hidden states per <=2048-token chunk under torch.utils.checkpoint
    (recompute in backward) — the full [tokens, 262144] never exists, forward or
    backward. Chunk path replicates Gemma4ForCausalLM exactly (lm_head then
    cap*tanh(z/cap)); equivalence tested against model logits.
    (c) **Balance loss without float scatter**: Switch-style E * sum f_e P_e over
    the candidate softmax, reorganized token-wise as gather(f, cand_ids).probs
    (deterministic on MPS — float-atomic scatter is not, DECISIONS #33d); f
    detached per Switch; per-sub-key-space terms over the full n1/n2 softmaxes;
    z-loss = mean logsumexp^2 of candidate logits.
    (d) **Anchor-5 finding (test-construction, not architecture)**: a random-init
    tiny Gemma cannot be overfitted through frozen heads — tied lm_head rows have
    norm ~0.11 and the frozen final RMSNorm bounds |h| ~ sqrt(d), capping logit
    separation at ~0.6 nats (CE floor ~4.46, observed across dense/hash/PK arms
    identically). The real E2B has trained embedding norms (hence softcap 30). The
    tiny fixture scales its tied embedding table x40; overfit then runs CE 18 ->
    0.03 in 600 steps; the anchor asserts CE < 0.10 within 250 steps and the full
    grad-flow contract (frozen grads None; A nonzero at step 1; U/V zero at step 1
    BY ALGEBRA — dL/dU proportional to A — and nonzero once A moves).

35. **2026-08-14 · Stage-6 data/cache decisions and findings:**
    (a) **Packing**: concat-and-chunk to seq_len+1 (trainer shifts within the row),
    remainder carried, BOS+doc+EOS separators — the -it tokenizer ships
    add_bos_token=False (chat template inserts <bos> textually), so raw docs prepend
    BOS explicitly. Doc boundaries + per-doc sources recorded per chunk.
    (b) **Gemma-4 chat template reality**: markers are `<|turn>role\n`...`<turn|>`
    (not gemma-3's start_of_turn); no `{% generation %}` support, so the assistant
    CE mask comes from char-span matching mapped through fast-tokenizer offsets;
    the closing `<turn|>` is masked IN (learn to end the turn). `enable_thinking`
    defaults false in the template itself — the phase-1 pin holds by default, and
    any thinking marker in a rendered row is a hard error.
    (c) **Interleave is a deterministic token-deficit scheduler** (no RNG): plan
    §3's fractions are TOKEN shares, and doc-level sampling misses them under
    doc-length disparity (QuixiMath docs are ~20x shorter than finepdfs). Greedy
    max-deficit feeding hits token targets exactly and is stronger than a seeded
    schedule. The seeded doc-level interleave() is retained as a utility.
    (d) **Held-out granularity finding**: web-source shards are ~1BT each (100
    files per 100BT repo), so the minimum hold-out is ONE shard per source (~1BT,
    ~5x the plan's ~200M target); QuixiMath's smaller files give 17 files ≈ 205M.
    Eval slices subsample within the held-out shards. File sets frozen; est_tokens
    refined by audit ratios. Exclusion is structural: the loader receives the
    complement file list and never sees held-out URLs (tested).
    (e) **Cache format**: safetensors per shard (values fp16, indices int32,
    position p predicts token p+1), token-id sha256 in file metadata; join
    verification hard-fails. Another MPS int64 finding: int64->int32 cast ON MPS is
    unstable — token hashing transfers to CPU first, then casts (#33c family).
    (f) Probe set: 7 strata (5 reserve sources + QuixiMath + chat), drawn from
    held-out shards, hash-manifest committed; the chat stratum quota is RESERVED
    pending the instruct pin. Tokenization/streaming run on host CPU by necessity;
    the platform contract's MPS-only rule governs model compute.
    (g) **Audit findings (all 8 repos now green** — report/data_audit_2026-08-14.log,
    plan §12.8 closed): finepdfs reserve repos carry heterogeneous extra columns
    across shards that break datasets schema casting — every loader path now goes
    through the explicit-files parquet builder with columns=["text"] pruning (which
    is also the training path, so audit exercises it). QuixiMath is a MULTI-CONFIG
    repo; pinned to its `1B_tokens` config (revisions.json "dataset_configs"), with
    hub file listings filtered to that subtree. Measured Gemma bytes/token: web
    sources 4.08-4.84, **QuixiMath 1.76** (math is token-dense) — the flat estimate
    was holding out ~half the math supplement; held-out builder now uses per-source
    measured ratios (QuixiMath: 10 files ~212M tokens; web sources: 1-shard
    granularity floor, ~550-840M each vs the plan's ~200M target — eval slices
    subsample within).
    (h) **Teacher benchmark (E4B-it bf16 on MPS, k=128 chunked top-k)**: ~1,886
    tokens/s at batch 1, FLAT in batch size (compute-bound) — projected 100BT cache
    build ≈ 614 days on this machine. Quantifies amendment §4's call: cache building
    is CUDA-phase work; the Metal pilot runs kd.mode=online with the teacher at
    ~1.9k tok/s inline.

36. **2026-08-15 · Kernel vendoring model (user directive).** QuixiCore-Metal
    kernels are VENDORED into `cambia/kernels/metal/` (verbatim per-file copies of
    the needed cores + substrate), iterated freely in-tree — including new
    Cambia-specific kernels — and ported back upstream as file copies if/when we
    decide. The repo is standalone: `xcrun metal` build over vendored src/ + a torch
    cpp_extension dispatch; no external kernel repo at build or run time. This is
    the AUM/ThunderMittens discipline, incl. the division principle (general
    algorithm/geometry work upstream-shaped; Cambia-specific fusions stay here) and
    a mandatory SYNC.md crossing log + NOTICE attribution. It supersedes the
    external-tk_torch-dependency framing in DECISIONS #19; everything else there
    stands: eager oracle, per-op default-off with gradcheck parity gates (which also
    enforce the MPS-bug catalog #31-35), profiler-named adoption queue, fused
    Cambia layer authoring gated on smoke + explicit go. "Patch torch" collapses
    into this mechanism (custom ops via extension, no torch fork); MLX rejected as
    substrate (HF deliverable, bitwise verification position, CUDA phase) but
    registered as a candidate quantized-teacher server and a stage-8 serving
    comparator, both gated on smoke numbers.

37. **2026-08-15 · Stage-7 trainer decisions and the resume-determinism finding:**
    (a) **Precision scheme**: no autocast — trunk runs natively in trunk_dtype
    (bf16), adapters/router stored fp32 and cast per-forward (the anchor-tested
    path); losses fp32 via the chunked discipline. (b) **Resume determinism,
    correctly formulated**: the checkpoint boundary is BITWISE (delta + optimizer
    moments + RNG reload exactly; AdamW step counters must reload to CPU — mapping
    them to mps puts bias correction on a different compute path). But the MPS
    backward is ULP-variant ACROSS MODEL INSTANCES: two identically-seeded trainers
    with no checkpoint anywhere diverge ~3e-8 after 6 steps (allocator/kernel
    context). So the resume test asserts bitwise at the boundary, loss-identical
    trajectory, and params within 1e-6 of the uninterrupted run — cross-instance
    bitwise equality is a platform impossibility, not a checkpoint defect.
    (c) **Stream position resume**: deterministic replay (skip N microbatches);
    cost linear in position — acceptable at pilot scale, revisit for 100BT.
    (d) Telemetry probe cost is bounded by run.telemetry_probe_seqs (overlay-
    tunable; metal pilot: 16/stratum ≈ 460K probe tokens per snapshot).
    (e) **wandb wired** (user request): project `cambia`, gated on run.wandb_enabled
    (metal_pilot overlay turns it on), deterministic run id from run_name so resumes
    continue the same wandb run; JSONL remains the always-on record (brief §2).
    Scalars only; telemetry under the telemetry/ namespace.

38. **2026-08-15 · OOM incident and standing memory guards.** The first performance
    bench crashed the machine: a full backward at seq 4096 through all 35 wrapped
    layers with NO activation checkpointing (brief §3 mandates it — it was not yet
    wired) and no allocator budget, with the E4B teacher resident. The k-loop's fp32
    gated lanes are all retained in the autograd graph (~GBs/layer), so backward
    activations exhausted unified memory and macOS went down. Standing guards, now
    defaults in every real-model entrypoint: (a) `torch.mps.set_per_process_memory_
    fraction(run.mps_memory_fraction)` (default 0.7) — over-budget allocation raises
    instead of swap-killing the machine; (b) `run.activation_checkpointing` default
    TRUE (HF per-layer recompute, use_reentrant=False; deterministic routers make
    the recompute exact); (c) `use_cache=False` on every trunk/teacher forward
    (training and measurement — no pointless KV cache); (d) the bench is staged and
    budget-aware: flushed per-section JSONL, backward measured at T=1024 first, the
    T=4096 backward runs only if the projected peak fits the budget, and the
    teacher benches in its own process with nothing else resident.

39. **2026-08-15 · Forward/backward optimization pass (user directive) — measured
    verdicts.** Profile (report/bench.jsonl; absolute numbers noisy — the machine
    was under variable load post-crash — within-run ratios cited):
    trunk fwd 3.8k tok/s; cambia fwd 2.2x trunk; wrapped layer 6.3-6.6x frozen MLP,
    dominated by fp32 lane traffic (8 x [T, d_f] gated lanes + tree), NOT dispatch;
    loss fwd+bwd ~600ms/4096 tok; checkpointed student step ~412 tok/s; driver peak
    27GB (vs 75GB+ OOM without checkpointing).
    **Adopted:** A-cast hoist (bitwise-identical, anchors green); fused AdamW
    (isolated step 25ms vs 37ms default — the bench's 2.5s "optimizer" reading was
    cross-median noise; bench now times it directly); activation checkpointing +
    train-mode fix (#38).
    **Rejected, with numbers:** batched-k schedules — 6-D gather/broadcast-bmm form
    17.8x end-to-end (86x layer), flat index_select+bmm form 216x layer: MPS
    gather/tiny-bmm paths are pathological; the k-loop with [B,T]-batched mid-size
    ops is the right eager schedule. bf16 lanes — only ~4% fwd / 20% bwd for a real
    numerics cost; parked. torch.compile over corrected_forward — 3.6x layer /
    1.52x e2e fwd BUT fails the parity gate on bf16 trunks: inductor fuses lane
    accumulation into bf16 (zero-A maxdiff 1.94 = the #32 signature) and dynamo
    errors inside the checkpointed backward; machinery kept (kernel_backend
    "compile" + xfail'd parity test), no profile enables it.
    **Conclusion:** eager is now at its structural limit; the remaining fwd/bwd
    headroom (the ~5-6x layer overhead = lane memory traffic) belongs to the fused
    Cambia layer kernel (amendment §6 authoring gate — profile evidence now exists)
    and the vendored loss kernels; the teacher wall belongs to the quantized-teacher
    path. Real-checkpoint zero-A gates re-verified bitwise after every change.

40. **2026-08-15 · Post-pilot platform is an AMD MI300X (user directive); laptop is
    best-effort.** The second platform is ROCm, not an NVIDIA node:
    `profiles/cuda_node.yaml` renamed to `profiles/mi300x.yaml` (torch-on-ROCm
    surfaces as device "cuda", so the schema enum is unchanged); `cambia/kernels/
    hip/` (vendoring from QuixiCore-ROCm) is confirmed as the real second backend,
    and the teacher-cache build (~614 days on Metal) is MI300X-phase work. The
    laptop is actively in use: no quiet-machine baselines — benches accept
    run-to-run noise, within-run ratios are the decision currency, and Metal
    optimization is best-effort (no further eager heroics; the fused-Metal-layer
    authoring question is parked unless the user raises it — big runs happen on
    the MI300X where the same profile discipline names the HIP kernel queue).

41. **2026-08-15 · Stage-8 eval decisions.** (a) Capture ratio implemented as the
    generic two-baseline comparator on per-sequence paired scores: percentile
    bootstrap on the ratio of mean gaps, denominator gap + CI always reported,
    `gates` = denominator significance (plan §6; shares gap_with_ci with the
    pre-check). (b) Dominant-expert tail metric: per sequence, the modal top-1
    selection pooled across ALL layers and positions (aggregation choice recorded
    here); worst decile of expert-group means vs overall. (c) Routing trace =
    manual greedy decode loop with KV cache (serving semantics), per-generated-
    token [layer, k] experts+gates; prefill not traced. (d) lm-eval task set pinned
    in code (incl. IFEval per amendment 2 §5); unpinned task names are errors;
    version pin = the lockfile. (e) P-3 instrument: loss ~ a + b·log(tokens) OLS
    over a trailing window, residual-bootstrap slope CI, analytic crossover.
    (f) Denominator pre-check now runnable end-to-end (E2B-it vs E4B-it per-source
    held-out CE); the instruct-formatted slice is reported PENDING the instruct
    pin, never silently skipped. (g) Zero-A eval identity comparisons are
    single-instance (score, wrap in place, score) — two instances would confound
    with cross-instance MPS ULP variance (#37); the tiny CI form uses the hash
    arm for bitwise (uniform gates exact on fp32), mirroring the anchor-4
    structure; the real bf16 model is bitwise for both arms.
