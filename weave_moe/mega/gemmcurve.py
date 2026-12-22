"""Backward-compatible re-export: see weave_moe.costmodel.gemmcurve."""
import sys as _sys
from ..costmodel import gemmcurve as _mod
_sys.modules[__name__] = _mod

