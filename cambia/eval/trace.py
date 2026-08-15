"""Routing-trace generation API (brief §10, plan §8): greedy decode that returns,
per generated token, the selected experts and gates at every layer. A manual decode
loop (KV cache on — serving semantics) so each step's routing capture is unambiguous."""

from __future__ import annotations

import torch

__all__ = ["generate_with_trace"]


@torch.no_grad()
def generate_with_trace(
    model,
    wrapped: list,
    input_ids: torch.Tensor,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
) -> tuple[torch.Tensor, list[dict]]:
    """input_ids [B, T] -> (output_ids [B, T+new], trace).

    trace[i] covers generated token i: {"experts": [n_layers, B, k] int64,
    "gates": [n_layers, B, k] fp32} (prefill routing is not traced; the trace is
    the decode-time story, which is what the serving claim is about).
    """
    device = next(model.parameters()).device
    ids = input_ids.to(device)
    for w in wrapped:
        w.capture_routing = True
    trace: list[dict] = []
    past = None
    try:
        step_input = ids
        for _ in range(max_new_tokens):
            out = model(step_input, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1]
            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1)
            else:
                nxt = logits.argmax(-1, keepdim=True)
            trace.append(
                {
                    "experts": torch.stack([w.last_routing[0][:, -1] for w in wrapped]).cpu(),
                    "gates": torch.stack([w.last_routing[1][:, -1] for w in wrapped]).cpu(),
                }
            )
            ids = torch.cat([ids, nxt], dim=-1)
            step_input = nxt
    finally:
        for w in wrapped:
            w.capture_routing = False
    return ids, trace
