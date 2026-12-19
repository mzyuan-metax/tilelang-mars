/*!
 * \file tl/hpcc/op/scan.cc
 * \brief HPCC implementation registration for tl scan lowering.
 */

#include "backend/common/op/scan.h"

#include "backend/common/target_utils.h"

namespace tvm {
namespace tl {

namespace {

bool MatchHpccScanTarget(Target target) {
  return TargetIsHpcc(target) || TargetIsCuTeDSL(target);
}

bool RegisterHpccScan() {
  RegisterCumSumImpl(CumSumImpl{
      "hpcc.CumSum",
      MatchHpccScanTarget,
      backend::scan::LowerCumSum,
  });
  RegisterCumMaxImpl(CumMaxImpl{
      "hpcc.CumMax",
      MatchHpccScanTarget,
      backend::scan::LowerCumMax,
  });
  return true;
}

const bool hpcc_scan_registered = RegisterHpccScan();

} // namespace

} // namespace tl
} // namespace tvm
