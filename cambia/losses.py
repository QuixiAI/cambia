"""Training losses (build-order stage 5; plan §4.1).

L = lambda_kd * KL(teacher_topk || student, T) + (1 - lambda_kd) * CE(data)
    + alpha_lb * L_balance + alpha_z * L_router_z

- KD-from-cache: teacher top-128 values renormalized to sum to 1; student side is the
  full-vocab log-softmax gathered at the cached indices; KL at temperature T (brief §6).
- Load balance: Switch-style aux loss over the 64-candidate softmax (off-candidate
  probability treated as zero — a documented bias), plus per-sub-key-space terms.
- Router z-loss on the candidate logits.
"""
