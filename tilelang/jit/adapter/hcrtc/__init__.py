"""HCRTC Backend for TileLang.

This module provides runtime compilation support using HPCC's HCRTC API.
"""

import logging

__all__ = [
    "HCRTCKernelAdapter",
    "TLHCRTCSourceWrapper",
    "HCRTCLibraryGenerator",
    "is_hcrtc_available",
    "check_hcrtc_available",
]

logger = logging.getLogger(__name__)

is_hcrtc_available = False
HCRTC_UNAVAILABLE_MESSAGE = (
    "HPCC HCRTC runtime is not available, HCRTC backend cannot be used. "
    "Please make sure HPCC_PATH is configured and libhcruntime.so can be loaded."
)

try:
    from tilelang.contrib.hcrtc import hcrtc  # noqa: F401

    is_hcrtc_available = True
except (ImportError, OSError) as e:
    logger.debug(f"HCRTC runtime import failed: {e}")


def check_hcrtc_available():
    """Check if HCRTC backend is available."""
    if not is_hcrtc_available:
        raise ImportError(HCRTC_UNAVAILABLE_MESSAGE)


if is_hcrtc_available:
    from .adapter import HCRTCKernelAdapter
    from .libgen import HCRTCLibraryGenerator
    from .wrapper import TLHCRTCSourceWrapper
else:

    class HCRTCKernelAdapter:
        """Dummy HCRTCKernelAdapter that raises ImportError."""

        def __init__(self, *args, **kwargs):
            raise ImportError(HCRTC_UNAVAILABLE_MESSAGE)

        @classmethod
        def from_database(cls, *args, **kwargs):
            raise ImportError(HCRTC_UNAVAILABLE_MESSAGE)

    class TLHCRTCSourceWrapper:
        """Dummy TLHCRTCSourceWrapper that raises ImportError."""

        def __init__(self, *args, **kwargs):
            raise ImportError(HCRTC_UNAVAILABLE_MESSAGE)

    class HCRTCLibraryGenerator:
        """Dummy HCRTCLibraryGenerator that raises ImportError."""

        def __init__(self, *args, **kwargs):
            raise ImportError(HCRTC_UNAVAILABLE_MESSAGE)
