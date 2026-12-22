"""Backward-compatible re-export: see weave_moe.costmodel.selector."""
import sys as _sys
from ..costmodel import selector as _mod
_sys.modules[__name__] = _mod

