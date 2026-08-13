"""HF-compatible Cambia model: frozen Gemma-4 trunk + routed rank-16 corrections.

Build-order stages 2-3. Will contain:

- Trunk loader + freeze audit: every trunk tensor `requires_grad=False`, trainable
  count asserted against `config.estimated_trainable_params` (brief §1.1), shapes
  cross-checked against plan §2.1 on the real checkpoint.
- The collapsed forward (brief §3), wrapping each `language_model.layers[i].mlp` of the
  stock transformers Gemma-4 classes — wrap, never fork (brief §1.2). Per token: thin
  reads t = x @ V, per-selected-expert cores A[idx] (gather over top-8), per-expert
  GeGLU nonlinearity, gated accumulation, and the collapsed down path
  `down(hbar) + c @ U_d.T`. The per-expert [d_f, d] matrix U @ A_e @ V^T is NEVER
  materialized outside the test-only reference module (brief §1.3; CI-enforced).
- Zero-init A-tables => exact zero corrections => Cambia == frozen Gemma at init
  (verification anchor 4). U/V init: PiSSA (top-r SVD of the frozen matrix);
  covariance init is a stubbed config option.
- PEFT-style save_pretrained/from_pretrained with delta-only safetensors, and the
  routing-trace generation output (plan §8).

The eager reference path implemented here is the permanent correctness oracle for any
fused backend under cambia/kernels/ (plan §7).
"""
