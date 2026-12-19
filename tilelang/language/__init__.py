"""Default TileLang language facade.

``tilelang.language`` re-exports the CUDA dialect so that ``import
tilelang.language as T`` yields the common surface plus CUDA extensions. Other
backends are reached explicitly via ``tilelang.<backend>.language`` (which build
on ``tilelang.language.common``).
"""

from __future__ import annotations
from tilelang.hpcc.target import check_hpcc_availability

if check_hpcc_availability:
    from tilelang.hpcc.language import *  # noqa: F401,F403
    from tilelang.hpcc.language import __all__ as __all__  # noqa: F401

    __tilelang_dialect__ = "hpcc"
else:
    from tilelang.cuda.language import *  # noqa: F401,F403
    from tilelang.cuda.language import __all__ as __all__  # noqa: F401

    __tilelang_dialect__ = "cuda"
