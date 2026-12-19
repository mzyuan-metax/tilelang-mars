from __future__ import annotations

from tvm.target import Target

from tilelang.backend.target import register_target_detector


def _target_ffi_api():
    from tilelang import _ffi_api

    return _ffi_api


def check_hpcc_availability() -> bool:
    """
    Check if HPCC is available on the system by locating the HPCC path.
    Returns:
        bool: True if HPCC is available, False otherwise.
    """
    try:
        from tilelang.contrib import htcc

        htcc.find_hpcc_path()
        return True
    except Exception:
        return False


def _detect_hpcc_target() -> Target | str | None:
    import torch

    if torch.version.hip is not None:
        return None
    if not check_hpcc_availability():
        return None

    return Target("hpcc")


def target_is_hpcc(target: Target) -> bool:
    return _target_ffi_api().TargetIsHpcc(target)


def target_has_async_copy(target: Target) -> bool:
    return _target_ffi_api().TargetHasAsyncCopy(target)


register_target_detector("hpcc", _detect_hpcc_target, override=True)
