"""Apple-silicon Metal backend: wrappers over QuixiCore-Metal's `tk_torch` binding.

Integration scope per amendment §5 (kernel *authoring* stays gated; the fused Cambia
layer is registered on the authoring queue, not started):

- `tk_torch` exposes raw fwd/bwd pairs and no autograd glue; the work here is thin
  `torch.autograd.Function` wrappers, one per op, each landing with a
  gradcheck-vs-eager parity test at pinned tolerances on mps.
- Every op is default-off until its wrapper and parity test are green;
  `kernel_backend: metal` flips on only the ops that have passed. The eager path in
  modeling_cambia.py remains the permanent oracle.
- Adoption order by measured value: KD/CE fused losses -> fused AdamW -> GeGLU +
  RMSNorm -> attention bwd chain (load-bearing: grads flow through frozen attention) ->
  quantized teacher + lm_head_candidates -> MoE grouped GEMMs (control arms only; the
  primary's collapse needs none).
- Known upstream gaps handled in wrappers, not stalled on: no RoPE backward exported
  (rotate-by-negative-theta or keep RoPE eager — tested either way); GeGLU variant must
  be pinned by a dedicated parity test against gelu_pytorch_tanh BEFORE adoption.

Local source: ~/QuixiCore/QuixiCore-Metal. The extension needs full Xcode + the
MetalToolchain component, so the parity suite is a local gate (`make verify`), not a
CI job. Until the first wrapper lands this import fails: ImportError == backend
unavailable (AUM contract).
"""

raise ImportError(
    "cambia.kernels.metal has no green ops yet; use kernel_backend='reference' "
    "(the eager path runs on the MPS device)"
)
