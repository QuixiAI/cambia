"""Evaluation harness (build-order stage 8; brief §10, plan §6, amendment 2).

Per-source held-out loss; capture ratio C_gap = (Q_cambia - Q_E2B) / (Q_E4B - Q_E2B) as
a generic two-baseline comparator with bootstrap CIs and reported denominators
(denominator-significance gating per plan §6 — see precheck.py, which gates KD runs);
lm-eval-harness glue (MMLU, ARC-C, HellaSwag, GSM8K, MATH subset, HumanEval) at a
pinned harness version, PLUS IFEval and chat-templated harness variants (amendment 2
§5) with thinking mode off and a post-training thinking-mode endpoint spot-check;
worst-decile-by-dominant-expert slicing; serving benchmark (tokens/s vs bare trunk);
routing-trace API for generation; the PREDICTIONS.md adjudication tables (P-1 IFEval
deltas + format-stratified occupancy; P-2 capture; P-3/C-6 loss-vs-tokens slopes with
CIs and crossover, on both token and wall-clock axes).
"""
