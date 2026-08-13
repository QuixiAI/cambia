# PREDICTIONS.md — pre-registered claims

House style: claims go on the record before the curves exist. Entries are dated and
append-only — verdicts get added later, never edited over. The eval module must be
able to produce the adjudicating table/figure for every entry (amendment 2 §4).

---

## P-1 · Instruct-capability quarantine (C-2 extension) — registered 2026-08-13

**Claim:** after matched training on the majority-web stream, Cambia's IFEval /
chat-behavior degradation from the `-it` baseline is **smaller** than the dense-LoRA
control's at matched trainable params.

**Mechanism on record** (the DECISIONS #20/#22 erasure-risk downgrade, now a tested
prediction): (a) the trunk is frozen — the capability's storage is untouchable;
(b) corrections are confined to rank-16 subspaces PiSSA-initialized from the *it*
weights, so a global "subtract the chat delta" is outside the hypothesis class;
(c) routing quarantines — web-text gradients concentrate in experts serving web-text
regions of hidden space, leaving chat-region routing largely untouched.
On-distribution behavior shift is possible; elimination is not.

**Instruments:** IFEval delta per arm; occupancy heatmaps on the format-stratified
probe set (chat-templated vs raw rows) — disjoint expert usage across formats is the
quarantine signature.

**Context:** the "forgets less" half of Biderman et al. 2024's LoRA result, tested in
the routed regime.

---

## P-2 · Capture ratio (C-5) — registered 2026-08-13

**Reviewer's registered range:** C_gap 0.2–0.5 on broad evals (single-digit
MMLU-class deltas). **Targeted-domain exception:** GSM8K-class math may jump 15–30
points, given the QuixiMath component and expert specialization.

**USER PREDICTION: [OPEN SLOT — request and record before the C2 read].**

---

## P-3 · Learning speed (new claim C-6) — registered 2026-08-13

**Claim:** at matched data from matched trunk knowledge, routed rank-16 modulation
learns **faster** than (a) a single dense adapter at matched trainable params, and
(b) unconstrained expert fine-tuning at matched active compute, in the ≤10B-token
regime. This is the "learns less" half of Biderman et al., predicted to be
**reversed by routing**.

**Deliverables:** loss-vs-tokens curves for all comparators; fitted slopes with CIs;
crossover-point estimate; reported on **both** x-axes — tokens (the scientific claim)
and wall-clock (the mechanical win).

**Comparators:** (a) is the existing dense-LoRA control — runs on Metal, C-6 round
one costs nothing new. (b) is a **registered deferred arm** (CUDA phase): a
free-upcycle fine-tune strains 128 GB and Metal throughput —
`configs/deferred/upcycle_control.yaml`, marked cuda-only.

---

## Registered future work — 2026-08-13

**Teacher-upgrade arm:** KD from `gemma-4-12B` or `26B-A4B` (same tokenizer family)
as the cheapest test of the larger-capability claim; a one-line config change when
authorized. Not phase 1.
