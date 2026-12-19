/*!
 * \file tl/backend/hpcc/op/finalize_reducer.cc
 * \brief HPCC implementation for tl.finalize_reducer AllReduce lowering.
 */

#include "backend/common/op/finalize_reducer.h"

#include "hpcc/target_utils.h"

#include <sstream>

namespace tvm {
namespace tl {

using namespace tirx;

namespace hpcc {

struct FinalizeReducer : backend::FinalizeReducerLowerer<FinalizeReducer> {
  static int WarpSize(Target target) { return TargetHpccGetWarpSize(target); }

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

bool MatchHpccFinalizeReducerTarget(Target target) {
  return TargetIsHpcc(target) || TargetIsCuTeDSL(target);
}

bool RegisterHpccFinalizeReducer() {
  RegisterFinalizeReducerImpl(FinalizeReducerImpl{
      "hpcc.FinalizeReducer",
      MatchHpccFinalizeReducerTarget,
      hpcc::FinalizeReducer::Lower,
  });
  return true;
}

const bool hpcc_finalize_reducer_registered = RegisterHpccFinalizeReducer();

} // namespace

} // namespace tl
} // namespace tvm
