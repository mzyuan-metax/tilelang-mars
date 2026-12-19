#pragma once

#include <tvm/tirx/stmt.h>

namespace tvm {
namespace tl {

struct HPCCMemcpyAsyncInjectResult {
  tvm::tirx::Stmt stmt;
  bool injected_hpcc_memcpy_async{false};
};

/*! \brief Inject HPCC memcpy_async lowering patterns into a statement.
 */
HPCCMemcpyAsyncInjectResult InjectHPCCMemcpyAsync(const tvm::tirx::Stmt &body,
                                                  const tvm::PrimExpr &mbar);

} // namespace tl
} // namespace tvm
