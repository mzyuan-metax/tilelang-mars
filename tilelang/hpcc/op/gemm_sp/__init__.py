"""HPCC sparse GEMM op registrations."""

from __future__ import annotations

from tilelang.tileop.gemm_sp.registry import register_gemm_sp_impl
from tilelang.hpcc.op.gemm_sp.gemm_sp_mma import GEMM_SP_INST_MMA_SP, GemmSPMMA
from tilelang.hpcc.target import target_is_hpcc


register_gemm_sp_impl("hpcc.GemmSPMMA", GEMM_SP_INST_MMA_SP, target_is_hpcc, GemmSPMMA)
