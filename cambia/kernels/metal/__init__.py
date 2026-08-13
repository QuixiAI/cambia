"""Apple-silicon Metal fast path — reserved, not implemented.

When it lands it follows AUM's self-contained pattern: MSL sources in src/, vendored
substrate in include/, an ObjC++ torch-MPS dispatch, JIT-built on import via
`xcrun metal` + torch.utils.cpp_extension. Until then this import fails so
`kernel_backend: metal` is cleanly unavailable.
"""

raise ImportError(
    "cambia.kernels.metal is not implemented yet; use kernel_backend='reference' "
    "(the eager path runs on the MPS device)"
)
