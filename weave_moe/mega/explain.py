"""Backward-compatible re-export: see weave_moe.costmodel.explain."""
import sys as _sys
from ..costmodel import explain as _mod
_sys.modules[__name__] = _mod

