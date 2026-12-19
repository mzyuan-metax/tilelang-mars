/*!
 * \file hpcc_runtime.h
 * \brief HPCC runtime helpers for TileLang.
 */
#ifndef TVM_TL_BACKEND_HPCC_RUNTIME_H_
#define TVM_TL_BACKEND_HPCC_RUNTIME_H_

namespace tvm {
namespace tl {

constexpr const char *tvm_hpcc_stream_set_access_policy_window =
    "__tvm_hpcc_stream_set_access_policy_window";
constexpr const char *tvm_hpcc_stream_reset_access_policy_window =
    "__tvm_hpcc_stream_reset_access_policy_window";

} // namespace tl
} // namespace tvm

#endif // TVM_TL_BACKEND_HPCC_RUNTIME_H_
