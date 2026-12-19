/*!
 * \file tl/backend/hpcc/op/atomic_reduce.cc
 * \brief HPCC implementation for tl.atomicmax/tl.atomicmin lowering.
 */

#include "backend/common/op/atomic_reduce.h"

#include "backend/common/target_utils.h"

namespace tvm {
namespace tl {

namespace {

bool MatchHpccAtomicReduceTarget(Target target) {
  return TargetIsHpcc(target) || TargetIsCuTeDSL(target);
}

bool RegisterHpccAtomicReduce() {
  RegisterAtomicReduceImpl(AtomicReduceImpl{
      "hpcc.AtomicReduce",
      MatchHpccAtomicReduceTarget,
      backend::AtomicReduce::InferLayout,
      backend::AtomicReduce::Lower,
  });
  return true;
}

const bool hpcc_atomic_reduce_registered = RegisterHpccAtomicReduce();

} // namespace

} // namespace tl
} // namespace tvm
