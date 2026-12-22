"""Compatibility shim: the kernel-base configuration now lives in ``kernel_base.py``.

The historical ``weave_moe.backends.nv.v2`` / ``weave_moe.mega.v2`` import surface keeps
working, but this module owns no logic.  Attribute access forwards to ``kernel_base`` so
lazily initialised globals (``torch``, ``symm_mem``, ``dist``) are never stale copies.

The verbatim-upstream ``_C.v2`` ABI is retired (see ``kernel_base._RETIRED_ABI``);
``v2_sgl`` survives only as a calibration identity, so a profile measured on that base is
never handed to a Weave inference buffer.
"""
from __future__ import annotations

from . import kernel_base as _kb

__all__ = [name for name in vars(_kb) if not name.startswith("__")]


def __getattr__(name: str):
    try:
        return getattr(_kb, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__():
    return sorted(set(__all__) | set(globals()))
