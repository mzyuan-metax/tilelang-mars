/*!
 * \file tl/hpcc/target_utils.h
 * \brief HPCC target attribute helpers.
 */

#ifndef TVM_TL_HPCC_TARGET_UTILS_H_
#define TVM_TL_HPCC_TARGET_UTILS_H_

#include <tvm/runtime/data_type.h>
#include <tvm/target/target.h>

namespace tvm {
namespace tl {

bool TargetIsHpcc(Target target);
bool TargetIsCuTeDSL(Target target);

bool TargetHpccHasAsyncCopy(Target target);
int TargetHpccGetWarpSize(Target target);

bool IsHpccVectorizableFP8(DataType dtype);
bool IsHpccVectorizableCast(DataType from_ty, DataType target_ty);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_HPCC_TARGET_UTILS_H_
