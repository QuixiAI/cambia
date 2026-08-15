"""lm-eval-harness glue (brief §10; amendment 2 §5): pinned task set including
IFEval, base + chat-templated variants, thinking off (the template default).
Imports are lazy — lm-eval is heavy and only eval entrypoints pay for it."""

from __future__ import annotations

__all__ = ["PINNED_TASKS", "build_harness_lm", "run_harness"]

# Pinned task set (plan §6 + amendment 2 §5). The harness VERSION pin is the
# lockfile's lm-eval entry; task names are pinned here.
PINNED_TASKS = [
    "mmlu",
    "arc_challenge",
    "hellaswag",
    "gsm8k",
    "minerva_math_algebra",  # the MATH subset
    "humaneval",
    "ifeval",  # amendment 2 §5: chat-behavior instrument (P-1)
]


def build_harness_lm(model, tokenizer, batch_size: int = 1):
    """Wrap the (possibly cambiafied) model for lm-eval. The model object is used
    as-is — deltas, routing and all."""
    from lm_eval.models.huggingface import HFLM

    return HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)


def run_harness(
    lm,
    tasks: list[str] | None = None,
    limit: int | None = None,
    chat_template: bool = False,
    fewshot_as_multiturn: bool = False,
) -> dict:
    """simple_evaluate over the pinned tasks. `chat_template=True` runs the
    chat-templated variant (amendment 2 §5); thinking stays off — the Gemma-4
    template defaults enable_thinking=false (DECISIONS #35b)."""
    import lm_eval

    tasks = tasks or PINNED_TASKS
    unknown = set(tasks) - set(PINNED_TASKS)
    if unknown:
        raise ValueError(f"unpinned task(s) {sorted(unknown)} — extend PINNED_TASKS explicitly")
    out = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        limit=limit,
        apply_chat_template=chat_template,
        fewshot_as_multiturn=fewshot_as_multiturn,
    )
    return {k: v for k, v in out["results"].items()}
