# Weave 公开异常体系：区分不支持配置、内核编译失败、多卡 IPC 异常与校准提醒。
"""Public exception and warning hierarchy for ``weave_moe``."""

from __future__ import annotations


class WeaveError(RuntimeError):
    """Base runtime exception for all Weave MoE errors."""


class WeaveUnsupportedConfigError(WeaveError, ValueError):
    """Raised when hardware, precision, EP size, or tensor shape is unsupported."""


class WeaveCompilationError(WeaveError):
    """Raised when CUDA JIT (nvcc) or ROCm AOT (hipcc/clang) compilation fails."""


class WeaveIPCError(WeaveError):
    """Raised when NVLink P2P symmetric memory or HIP IPC setup fails."""


class WeaveCalibrationWarning(RuntimeWarning):
    """Emitted once per shape when no L1 OpProfile is found and Weave falls back."""


__all__ = [
    "WeaveError",
    "WeaveUnsupportedConfigError",
    "WeaveCompilationError",
    "WeaveIPCError",
    "WeaveCalibrationWarning",
]
