"""Product-key router and its control variants (build-order stage 4; brief §4).

- product_key: q = x @ W_q^T (per-layer W_q default), split q1/q2; sub-keys K1 [n1, 128],
  K2 [n2, 128]; approximate top-k: top-8 of s1 x top-8 of s2 -> 64 candidates -> final
  top-8; gates = softmax over the selected 8. Balance machinery config-gated: BatchNorm
  on q, Switch-style aux loss over the 64-candidate softmax, router z-loss.
- hash: fixed random balanced top-8 assignment, deterministic, no params, fixed uniform
  gates (1/8 each).
- staged: product-key with k-means-initialized keys and a freeze-then-unfreeze schedule.
- none: dense-LoRA control (E=1, N=1) — no router at all.

All variants sit behind one interface so arms are configs, not code forks (brief §9).
"""
