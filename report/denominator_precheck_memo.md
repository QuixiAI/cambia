# Denominator pre-check memo — TEMPLATE (amendment 2 §2)

**Gate:** no KD run starts before this memo is filled in.
**Pair:** `unsloth/gemma-4-E2B-it` (student trunk) vs `unsloth/gemma-4-E4B-it`
(teacher), both at the pinned revisions in `configs/manifests/revisions.json`.
**Procedure:** four forward passes, no training — each model over (a) the held-out
web slices, (b) the instruct-formatted eval slice. Per-sequence mean losses, paired;
gap + bootstrap CI via `cambia.eval.precheck.gap_with_ci`.

| Slice | n seq | E2B-it loss | E4B-it loss | Gap | 95% CI | Significant? |
|---|---|---|---|---|---|---|
| held-out web (per source × 5) | | | | | | |
| instruct-formatted | | | | | | |

**Registered expectation:** the web gap is thinner than the base pair's would have
been; the instruction-shaped gap is where the denominator lives. Weak-denominator
evals do not gate C_gap (plan §6).

**Read:** [filled in at run time — which slices carry a statistically real
denominator, and therefore where C-5's capture ratio will be read.]

- Run date:
- Config / revisions:
- Verdict:
