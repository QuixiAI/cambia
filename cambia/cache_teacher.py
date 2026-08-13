"""Teacher-logit cache builder (build-order stage 6; brief §6 — gates C1).

One gemma-4-E4B forward pass (bf16) over the pinned, tokenized, packed primary stream.
Per position: top-128 logit values (fp16) + indices (int32), sharded 1:1 with data
shards, memory-mapped, with a manifest carrying dtype/shape/hashes including a hash of
each shard's token ids — the dataloader joins by (shard, position) and a hash mismatch
is a hard fail. Includes a validation mode that recomputes random positions with the
live teacher and asserts agreement.
"""
