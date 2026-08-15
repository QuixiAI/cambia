"""Serving benchmark (plan §6): decode tokens/s, collapsed Cambia vs bare trunk,
B in {1, 4, 16, 64}. The claim under test is DENSE-COST serving — the wrapped
model's decode rate should sit near the trunk's."""

from __future__ import annotations

import time

import torch

__all__ = ["serving_bench"]


@torch.no_grad()
def _decode_rate(model, prompt: torch.Tensor, new_tokens: int) -> float:
    device = next(model.parameters()).device
    prompt = prompt.to(device)
    out = model(prompt, use_cache=True)
    past = out.past_key_values
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.time()
    for _ in range(new_tokens):
        out = model(nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    if device.type == "mps":
        torch.mps.synchronize()
    dt = time.time() - t0
    return prompt.shape[0] * new_tokens / dt


def serving_bench(
    model,
    vocab: int,
    batch_sizes: tuple[int, ...] = (1, 4, 16, 64),
    prompt_len: int = 128,
    new_tokens: int = 64,
    seed: int = 0,
) -> dict[int, float]:
    """tokens/s (summed over the batch) per batch size, greedy decode."""
    torch.manual_seed(seed)
    rates = {}
    for b in batch_sizes:
        prompt = torch.randint(0, vocab, (b, prompt_len))
        _decode_rate(model, prompt, 8)  # warmup
        rates[b] = round(_decode_rate(model, prompt, new_tokens), 1)
    return rates
