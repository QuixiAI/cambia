"""Optional fused-kernel backends (deferred by design — brief §1.4: reference first).

Layout mirrors AUM's kernels/ package: each backend is a self-contained subpackage that
raises ImportError when unavailable (missing hardware or toolchain), so availability is
a try/except import and tests can `pytest.importorskip`.

  metal/  Apple-silicon fast path (torch MPS dispatch, `xcrun metal`-built MSL) — reserved
  hip/    AMD ROCm fast path — reserved

First training runs use the eager reference path in modeling_cambia.py on the MPS
device; it stays the permanent correctness oracle every backend is validated against
(plan §7). Kernel work starts only if pilot throughput numbers demand it, and only when
asked (brief §1.4).
"""
