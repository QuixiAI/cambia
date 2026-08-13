"""AMD ROCm/HIP fast path — reserved, not implemented.

Planned to live alongside kernels/metal with the same contract: self-contained build,
ImportError when unavailable, validated against the eager reference oracle.
"""

raise ImportError("cambia.kernels.hip is not implemented yet; use kernel_backend='reference'")
