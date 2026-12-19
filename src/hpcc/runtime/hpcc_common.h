/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file hpcc_common.h
 * \brief Common utilities for HPCC
 */
#ifndef TVM_RUNTIME_HPCC_HPCC_COMMON_H_
#define TVM_RUNTIME_HPCC_HPCC_COMMON_H_

#include <hcr/hc_runtime_api.h>
#include <tvm/ffi/function.h>

#include "runtime/workspace_pool.h"

namespace tvm {
namespace runtime {

#define HPCC_DRIVER_CALL(x)                                                    \
  {                                                                            \
    hcError_t result = x;                                                      \
    if (result != hcSuccess && result != hcErrorDeinitialized) {               \
      const char *msg = hcGetErrorName(result);                                \
      TVM_FFI_THROW(HPCCError) << "" #x " failed with error: " << msg;         \
    }                                                                          \
  }

#define HPCC_CALL(func)                                                        \
  {                                                                            \
    hcError_t e = (func);                                                      \
    TVM_FFI_ICHECK(e == hcSuccess) << "HPCC: " << hcGetErrorString(e);         \
  }

/*! \brief Thread local workspace */
class HPCCThreadEntry {
public:
  /*! \brief thread local pool*/
  WorkspacePool pool;
  /*! \brief constructor */
  HPCCThreadEntry();
  // get the threadlocal workspace
  static HPCCThreadEntry *ThreadLocal();
};
} // namespace runtime
} // namespace tvm
#endif // TVM_RUNTIME_HPCC_HPCC_COMMON_H_
