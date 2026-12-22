"""Vendor backends for Weave MegaMoE.

``weave_moe.backends.nv`` holds the NVIDIA (SM100 / SM90) dispatch and symmetric-buffer
implementations; ``weave_moe.backends.amd`` holds the AMD gfx942 (MI308X) EP8 runtime and
code-object registry.  This package exists so ``find_packages()`` discovers both vendor
subpackages explicitly instead of relying on ``include_package_data`` side effects.

Importing this package does not import either vendor backend: each is imported lazily by
:mod:`weave_moe.mega` / :mod:`weave_moe.ops` so a CPU-only host stays importable.
"""
from __future__ import annotations

__all__ = ["amd", "nv"]
