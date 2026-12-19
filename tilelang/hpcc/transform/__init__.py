"""HPCC-specific transformation frontends."""

from .. import _ffi_api


def LowerHPCCIntrin():
    """LowerHPCCIntrin"""
    return _ffi_api.LowerHPCCIntrin()  # type: ignore


__all__ = ["LowerHPCCIntrin"]
