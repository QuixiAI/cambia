"""Data pipeline (build-order stage 6; brief §7, plan §3).

Streaming `datasets` over the plan §3.1 repos at pinned revisions; Gemma tokenizer at a
pinned revision; concat-and-chunk packing to seq_len with document boundaries recorded;
deterministic 99:1 interleave of primary blend : QuixiMath by seeded schedule. Held-out
shards excluded by manifest (exclusion spot-checked in CI); probe-set builder (4,096
stratified sequences, hashed manifest, committed).

First deliverable: the `data audit` command — resolve all eight repos, print revision
hashes, sample each, re-count a sample in Gemma tokens (plan §12.8).
"""
