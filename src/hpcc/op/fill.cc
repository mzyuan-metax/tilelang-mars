/*!
 * \file tl/backend/hpcc/op/fill.cc
 * \brief HPCC implementation for tl.fill lowering.
 */

#include "backend/common/op/fill.h"

#include "backend/common/target_utils.h"

namespace tvm {
namespace tl {

namespace {

bool MatchHpccFillTarget(Target target) {
  return TargetIsHpcc(target) || TargetIsCuTeDSL(target);
}

bool RegisterHpccFill() {
  RegisterFillImpl(FillImpl{
      "hpcc.Fill",
      MatchHpccFillTarget,
      backend::Fill::Lower,
  });
  return true;
}

const bool hpcc_fill_registered = RegisterHpccFill();

} // namespace

} // namespace tl
} // namespace tvm
