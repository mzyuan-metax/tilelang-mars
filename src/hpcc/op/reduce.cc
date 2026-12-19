/*!
 * \file tl/backend/hpcc/op/reduce.cc
 * \brief HPCC implementation for tl.reduce AllReduce lowering.
 */

#include "backend/common/op/reduce.h"

#include "backend/common/target_utils.h"

#include <sstream>

namespace tvm {
namespace tl {

using namespace tirx;

namespace hpcc {

struct Reduce : backend::ReduceLowerer<Reduce> {
  static bool SupportsFp16Bf16NanReduce(Target target) {
    return TargetIsHpcc(target);
  }

  static int GetPreferedVectorizedSize(DataType dt, Target target) {
    if (!TargetIsHpcc(target)) {
      return 1;
    }
    return backend::reduce::GetPreferedVectorizedSize(dt);
  }

  static std::string MakeBatchAllReduce(std::string reducer,
                                        int reducing_threads, int scale,
                                        PrimExpr thread_offset,
                                        PrimExpr all_threads, int batch,
                                        int workspace_stride, Target target) {
    std::stringstream ss;
    ss << "tl::AllReduce<" << reducer << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset << ", tl::SyncThreadsBarrier"
       << ", " << batch << ", " << workspace_stride << ">::run_batch";
    return ss.str();
  }

  static std::string MakeScalarAllReduce(std::string reducer,
                                         int reducing_threads, int scale,
                                         PrimExpr thread_offset,
                                         PrimExpr all_threads, Target target) {
    std::stringstream ss;
    ss << "tl::AllReduce<" << reducer << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset << ">::run";
    return ss.str();
  }
};

} // namespace hpcc

namespace {

bool MatchHpccReduceTarget(Target target) {
  return TargetIsHpcc(target) || TargetIsCuTeDSL(target);
}

bool RegisterHpccReduce() {
  RegisterReduceImpl(ReduceImpl{
      "hpcc.Reduce",
      MatchHpccReduceTarget,
      hpcc::Reduce::Lower,
  });
  return true;
}

const bool hpcc_reduce_registered = RegisterHpccReduce();

} // namespace

} // namespace tl
} // namespace tvm
