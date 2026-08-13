"""Evaluation harness (build-order stage 8; brief §10, plan §6).

Per-source held-out loss; capture ratio C_gap = (Q_cambia - Q_E2B) / (Q_E4B - Q_E2B) as
a generic two-baseline comparator with bootstrap CIs and reported denominators;
lm-eval-harness glue (MMLU, ARC-C, HellaSwag, GSM8K, MATH subset, HumanEval) at a
pinned harness version; worst-decile-by-dominant-expert slicing; serving benchmark
(tokens/s vs bare trunk); routing-trace API for generation.
"""
