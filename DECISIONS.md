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
