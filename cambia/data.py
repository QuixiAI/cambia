"""Data pipeline (build-order stage 6; brief §7, plan §3, amendment 2 §3).

Streaming `datasets` over the plan §3.1 repos at the commit hashes pinned in
`configs/manifests/revisions.json`; Gemma tokenizer from the -it repo at its pinned
revision; concat-and-chunk packing to seq_len with document boundaries recorded.
Deterministic seeded interleave of three components: primary blend, QuixiMath
supplement (1%), and the instruct stream (5-10% once `data.instruct_dataset` pins —
open user pin), chat-templated with the Gemma 4 template, thinking mode OFF.
Rows carry a format tag (chat vs raw) and an assistant-token mask: KD applies to all
positions; CE is masked to assistant tokens on chat rows only (amendment 2 §3.2).

Held-out shards excluded by manifest (exclusion spot-checked in CI). Probe-set
builder: 4,096 stratified sequences, FORMAT-STRATIFIED (chat-templated vs raw rows —
the P-1 quarantine instrument), hashed manifest, committed.

First deliverable: the `data audit` command — resolve all repos against
revisions.json, print hashes, sample each, re-count a sample in Gemma tokens
(plan §12.8).
"""
