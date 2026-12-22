"""Backward-compatible re-export: see weave_moe.costmodel.model."""
import sys as _sys
from ..costmodel import model as _model
_sys.modules[__name__] = _model

