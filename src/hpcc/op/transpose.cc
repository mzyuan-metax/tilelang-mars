/*!
 * \file tl/backend/hpcc/op/transpose.cc
 * \brief HPCC implementation for tl.transpose lowering.
 */

#include "backend/common/op/transpose.h"

#include "backend/common/target_utils.h"

namespace tvm {
namespace tl {

namespace {

bool MatchHpccTransposeTarget(Target target) {
  return TargetIsHpcc(target) || TargetIsCuTeDSL(target);
}

bool RegisterHpccTranspose() {
  RegisterTransposeImpl(TransposeImpl{
      "hpcc.Transpose",
      MatchHpccTransposeTarget,
      backend::Transpose::Lower,
  });
  return true;
}

const bool hpcc_transpose_registered = RegisterHpccTranspose();

} // namespace

} // namespace tl
} // namespace tvm
