"""Apple-silicon Metal backend: kernels VENDORED from QuixiCore-Metal, built in-repo.

The vendoring model (DECISIONS #36, user-directed; the AUM/ThunderMittens pattern):
kernel sources and the substrate they need are copied verbatim into src/ and
include/, iterated freely in-tree (including new Cambia-specific kernels), and port
back upstream as file copies if/when we choose — SYNC.md logs every crossing, NOTICE
carries attribution. This repo stays standalone: the build is `xcrun metal` over
src/*.metal plus a torch cpp_extension dispatch, compiled on import — no external
kernel repo at build or run time.

Standing rules (amendments 1 §5, unchanged by vendoring):
- The eager path in modeling_cambia.py remains the permanent correctness oracle.
- Every op is default-off until its autograd wrapper + gradcheck-vs-eager parity
  test are green on mps; `kernel_backend: metal` flips on only passed ops.
- Parity tests enforce the MPS-bug catalog (DECISIONS #31-35): no int64 modulo
  above 2^32, no nondeterministic float atomics, pinned reduction orders where the
  anchors demand bitwise.
- The profiler names the adoption queue (stage-7 smoke report), predicted order:
  KD/CE fused losses -> quantized teacher (base_q/qgemm/lm_head) -> fused adamw ->
  geglu/rms_norm -> attention bwd chain -> MoE grouped GEMMs (control arms only).
- The fused Cambia layer stays on the authoring queue, gated on the smoke profile
  plus explicit user go (amendment §6).

Until the first op is vendored this import fails: ImportError == backend
unavailable (the AUM contract).
"""

raise ImportError(
    "cambia.kernels.metal has no vendored ops yet; use kernel_backend='reference' "
    "(the eager path runs on the MPS device)"
)
