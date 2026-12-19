/*!
 * \file tl/backend/hpcc/op/gemm.cc
 * \brief HPCC implementation for tl.gemm instruction selection.
 */

#include "op/gemm.h"

#include "hpcc/target_utils.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/transform.h>

#include <cmath>
#include <limits>
#include <utility>

namespace tvm {
namespace tl {

using namespace tirx;

namespace hpcc {

namespace {

constexpr const char *kHpccMMA = "hpcc.mma";

bool CheckWgmma(const GemmNode &op) {
  if (op.b_.scope() != "shared.dyn" && op.b_.scope() != "shared") {
    return false;
  }

  if (op.c_->dtype == DataType::Float(16)) {
    if (op.a_->dtype == DataType::Float(16) &&
        op.b_->dtype == DataType::Float(16))
      return op.k_ % 16 == 0;
    if (op.a_->dtype.is_float8() && op.b_->dtype.is_float8())
      return (!op.transA_) && op.transB_ && op.k_ % 32 == 0;
    return false;
  }
  if (op.c_->dtype == DataType::Float(32)) {
    if (op.a_->dtype == DataType::Float(16) &&
        op.b_->dtype == DataType::Float(16))
      return op.k_ % 16 == 0;
    if (op.a_->dtype == DataType::BFloat(16) &&
        op.b_->dtype == DataType::BFloat(16))
      return op.k_ % 16 == 0;
    if (op.a_->dtype == DataType::Float(32) &&
        op.b_->dtype == DataType::Float(32))
      return (!op.transA_) && op.transB_ && op.k_ % 8 == 0;
    if (op.a_->dtype.is_float8() && op.b_->dtype.is_float8())
      return (!op.transA_) && op.transB_ && op.k_ % 32 == 0;
    return false;
  }
  if (op.c_->dtype == DataType::Int(32)) {
    if (op.a_->dtype == DataType::Int(8) && op.b_->dtype == DataType::Int(8))
      return (!op.transA_) && op.transB_ && op.k_ % 32 == 0;
    if (op.a_->dtype == DataType::Int(8) && op.b_->dtype == DataType::UInt(8))
      return (!op.transA_) && op.transB_ && op.k_ % 32 == 0;
    if (op.a_->dtype == DataType::UInt(8) && op.b_->dtype == DataType::Int(8))
      return (!op.transA_) && op.transB_ && op.k_ % 32 == 0;
    if (op.a_->dtype == DataType::UInt(8) && op.b_->dtype == DataType::UInt(8))
      return (!op.transA_) && op.transB_ && op.k_ % 32 == 0;
    return false;
  }
  return false;
}

std::pair<int, int>
ComputeDefaultWarpPartition(const GemmWarpPolicyNode &policy, int M, int N,
                            int num_warps, int k_n_per_warp) {
  int m_warp = 1, n_warp = 1;
  constexpr int kMPerWarp = 16;

  ICHECK(M % kMPerWarp == 0)
      << "M must be divisible by " << kMPerWarp << ", but got " << M;
  ICHECK(N % k_n_per_warp == 0)
      << "N must be divisible by " << k_n_per_warp << ", but got " << N;

  auto is_valid = [&](int m, int n) {
    return m * n == num_warps && M % (m * kMPerWarp) == 0 &&
           N % (n * k_n_per_warp) == 0;
  };

  bool found = false;
  if (policy.IsFullRow()) {
    for (int m = num_warps; m >= 1; m--) {
      if (num_warps % m != 0 || !is_valid(m, num_warps / m))
        continue;
      m_warp = m;
      n_warp = num_warps / m;
      found = true;
      break;
    }
  } else if (policy.IsFullCol()) {
    for (int n = num_warps; n >= 1; n--) {
      if (num_warps % n != 0 || !is_valid(num_warps / n, n))
        continue;
      n_warp = n;
      m_warp = num_warps / n;
      found = true;
      break;
    }
  } else if (policy.IsSquare()) {
    float ideal_ratio = N > 0 ? static_cast<float>(M) / N : 1.0f;

    float best_balance = std::numeric_limits<float>::max();
    for (int m = 1; m <= num_warps; m++) {
      if (num_warps % m != 0)
        continue;
      int n = num_warps / m;
      if (!is_valid(m, n))
        continue;

      float m_per_warp = static_cast<float>(M) / (m * kMPerWarp);
      float n_per_warp = static_cast<float>(N) / (n * k_n_per_warp);
      float balance = std::abs(m_per_warp / n_per_warp - ideal_ratio);
      if (balance < best_balance) {
        best_balance = balance;
        m_warp = m;
        n_warp = n;
        found = true;
      }
    }
  } else {
    ICHECK(0) << "Unknown GemmWarpPolicy";
  }

  if (!found) {
    LOG(FATAL) << "No valid warp partition for T.gemm: M=" << M << ", N=" << N
               << " cannot be evenly covered by " << num_warps
               << " warps (policy="
               << (policy.IsFullRow()   ? "FullRow"
                   : policy.IsFullCol() ? "FullCol"
                                        : "Square")
               << "). Each warp must own a multiple of " << kMPerWarp
               << " rows and " << k_n_per_warp
               << " columns; adjust `threads` or the block tile shape.";
  }

  ICHECK(m_warp * n_warp == num_warps)
      << "m_warp * n_warp must equal num_warps, m_warp: " << m_warp
      << ", n_warp: " << n_warp << ", num_warps: " << num_warps;
  policy.m_warp = m_warp;
  policy.n_warp = n_warp;
  return {m_warp, n_warp};
}

} // namespace

struct Gemm {
  static String SelectInst(const GemmNode &op, int block_size, Target target) {
    return kHpccMMA;
  }

  static std::pair<int, int>
  ComputeWarpPartition(const GemmWarpPolicyNode &policy, int M, int N,
                       int block_size, Target target, String gemm_inst) {
    int num_warps = block_size / TargetHpccGetWarpSize(target);
    int k_n_per_warp = 16;
    return ComputeDefaultWarpPartition(policy, M, N, num_warps, k_n_per_warp);
  }

  static bool ReuseExistingSharedLayout(String gemm_inst) {
    return gemm_inst == kHpccMMA;
  }

  static String InstructionKind(String gemm_inst) {
    if (gemm_inst == kHpccMMA) {
      return "mma";
    }
    return "unknown";
  }
};

} // namespace hpcc

namespace {

bool MatchHpccGemmTarget(Target target) {
  return TargetIsHpcc(target) || TargetIsCuTeDSL(target);
}

bool RegisterHpccGemm() {
  RegisterGemmImpl(GemmImpl{
      "hpcc.Gemm",
      MatchHpccGemmTarget,
      hpcc::Gemm::SelectInst,
      hpcc::Gemm::ComputeWarpPartition,
      hpcc::Gemm::ReuseExistingSharedLayout,
  });
  return true;
}

const bool hpcc_gemm_registered = RegisterHpccGemm();

} // namespace

} // namespace tl
} // namespace tvm
