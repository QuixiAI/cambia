"""Routing-health telemetry (wired from step 0 of training; brief §8, plan §4.5).

On a config cadence over the pinned probe set: per-layer mean routing distribution pi
-> E_occ = exp(-sum pi ln pi); CENTERED gate-vector covariance participation ratio
R_route (full [E, E] covariance, offline on probe data); Jaccard overlap of top-8
selections vs the previous telemetry checkpoint (churn); router entropy; per-source
occupancy heatmap data — including the FORMAT-stratified split (chat-templated vs raw
probe rows), which is P-1's quarantine instrument (disjoint expert usage across
formats). Everything also lands in JSONL so a run can be diagnosed from logs alone.
"""
