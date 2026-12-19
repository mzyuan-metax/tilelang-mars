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
 * \file hpcc_module.cc
 */
#include "hpcc_module.h"

#include <cstddef>
#include <hcr/hc_runtime_api.h>
#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

#include <array>
#include <mutex>
#include <string>

#include "hpcc_common.h"
#include "runtime/metadata.h"
#include "runtime/pack_args.h"
#include "runtime/thread_storage_scope.h"
#include "support/bytes_io.h"

namespace tvm {
namespace runtime {

inline void EnsureCurrentDeviceContext(int device_id) {
  // Driver API entry points require a current context on this thread.
  // `hcGetDevice` reports the logical device, but it does not guarantee the
  // primary context is bound.
  HPCC_CALL(hcSetDevice(device_id));
}

// Module to support thread-safe multi-GPU execution.
// hcModule_t is a per-GPU module
// The runtime will contain a per-device module table
// The modules will be lazily loaded
class HPCCModuleNode : public ffi::ModuleObj {
public:
  explicit HPCCModuleNode(std::string data, std::string fmt,
                          ffi::Map<ffi::String, FunctionInfo> fmap,
                          std::string hpcc_source)
      : data_(data), fmt_(fmt), fmap_(fmap), hpcc_source_(hpcc_source) {
    std::fill(module_.begin(), module_.end(), nullptr);
  }
  // destructor
  ~HPCCModuleNode() {
    for (size_t i = 0; i < module_.size(); ++i) {
      if (module_[i] != nullptr) {
        HPCC_CALL(hcSetDevice(static_cast<int>(i)));
        HPCC_DRIVER_CALL(hcModuleUnload(module_[i]));
      }
    }
  }

  const char *kind() const final { return "hpcc"; }

  int GetPropertyMask() const final {
    return ffi::Module::kBinarySerializable | ffi::Module::kRunnable;
  }
  ffi::Optional<ffi::Function> GetFunction(const ffi::String &name) final;

  ffi::Bytes SaveToBytes() const final {
    std::string buffer;
    support::BytesOutStream stream(&buffer);
    stream.Write(fmt_);
    stream.Write(fmap_);
    stream.Write(data_);
    return ffi::Bytes(std::move(buffer));
  }

  ffi::String InspectSource(const ffi::String &format) const final {
    if (format == fmt_)
      return data_;
    if (hpcc_source_.length() != 0) {
      return hpcc_source_;
    } else {
      if (fmt_ == "fatbin")
        return data_;
      return "";
    }
  }

  // get a mcfunction_t from primary context in device_id
  hcFunction_t GetFunc(int device_id, const std::string &func_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    // must recheck under the lock scope

    if (module_[device_id] == nullptr) {
      HPCC_DRIVER_CALL(hcModuleLoadData(&(module_[device_id]), data_.c_str()));
    }
    hcFunction_t func;
    hcError_t result =
        hcModuleGetFunction(&func, module_[device_id], func_name.c_str());
    if (result != hcSuccess) {
      const char *msg = hcGetErrorName(result);
      TVM_FFI_THROW(HPCCError) << "hcModuleGetFunction " << func_name
                               << " failed with error: " << msg;
    }
    return func;
  }
  // get a global var from primary context in device_id
  hcDeviceptr_t GetGlobal(int device_id, const std::string &global_name,
                          size_t expect_nbytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    // must recheck under the lock scope
    if (module_[device_id] == nullptr) {
      HPCC_DRIVER_CALL(hcModuleLoadData(&(module_[device_id]), data_.c_str()));
    }
    hcDeviceptr_t global = nullptr;
    size_t nbytes = 0;

    HPCC_DRIVER_CALL(hcModuleGetGlobal(&global, &nbytes, module_[device_id],
                                       global_name.c_str()));
    TVM_FFI_ICHECK_EQ(nbytes, expect_nbytes);
    return global;
  }

private:
  // the binary data
  std::string data_;
  // The format
  std::string fmt_;
  // function information table.
  ffi::Map<ffi::String, FunctionInfo> fmap_;
  // The hpcc source.
  std::string hpcc_source_;
  // the internal modules per GPU, to be lazily initialized.
  std::array<hcModule_t, kMaxNumGPUs> module_;
  // internal mutex when updating the module
  std::mutex mutex_;
};

// a wrapped function class to get packed func.
class HPCCWrappedFunc {
public:
  // initialize the HPCC function.
  void Init(HPCCModuleNode *m, ffi::ObjectPtr<ffi::Object> sptr,
            const std::string &func_name, size_t num_void_args,
            const ffi::Array<ffi::String> &launch_param_tags) {
    m_ = m;
    sptr_ = sptr;
    func_name_ = func_name;
    std::fill(fcache_.begin(), fcache_.end(), nullptr);
    launch_param_config_.Init(num_void_args, launch_param_tags);
  }
  // invoke the function with void arguments
  void operator()(ffi::PackedArgs args, ffi::Any *rv, void *packed_args,
                  size_t packed_nbytes) const {
    int device_id;
    HPCC_CALL(hcGetDevice(&device_id));
    EnsureCurrentDeviceContext(device_id);
    ThreadWorkLoad wl = launch_param_config_.Extract(args);

    if (fcache_[device_id] == nullptr) {
      fcache_[device_id] = m_->GetFunc(device_id, func_name_);
    }

    hcStream_t strm =
        static_cast<hcStream_t>(TVMFFIEnvGetStream(kDLHPCC, device_id));
    hcError_t result;

    TVM_FFI_ICHECK(wl.grid_dim(0) > 0 && wl.grid_dim(1) > 0 &&
                   wl.grid_dim(2) > 0)
        << "HPCCLaunch Error: grid dimension must be positive, but got"
        << " grid=(" << wl.grid_dim(0) << "," << wl.grid_dim(1) << ","
        << wl.grid_dim(2) << ")"
        << " in kernel " << func_name_
        << ". A zero grid dimension is often caused by a dynamic shape"
        << " (e.g. num_tokens) being 0 at runtime.";

    hcGetLastError();

    void *config[] = {HC_LAUNCH_PARAM_BUFFER_POINTER, packed_args,
                      HC_LAUNCH_PARAM_BUFFER_SIZE, &packed_nbytes,
                      HC_LAUNCH_PARAM_END};
    if (launch_param_config_.use_cooperative_launch()) {
      hcLaunchConfigExtension launch_config;
      launch_config.gridDimX = wl.grid_dim(0);
      launch_config.gridDimY = wl.grid_dim(1);
      launch_config.gridDimZ = wl.grid_dim(2);
      launch_config.blockDimX = wl.block_dim(0);
      launch_config.blockDimY = wl.block_dim(1);
      launch_config.blockDimZ = wl.block_dim(2);
      launch_config.sharedMemBytes = wl.dyn_shmem_size;
      launch_config.hStream = strm;
      hcLaunchAttribute attribute_ub[1];
      attribute_ub[0].id = hcLaunchAttributeCooperative;
      attribute_ub[0].val.cooperative = 1;
      launch_config.attrs = attribute_ub;
      launch_config.numAttrs = 1;
      result =
          hcModuleLaunchKernelEx(&launch_config, fcache_[device_id], nullptr,
                                 reinterpret_cast<void **>(&config));
    } else {
      // HPCC supports only extra_args.
      result = hcModuleLaunchKernel(
          fcache_[device_id], wl.grid_dim(0), wl.grid_dim(1), wl.grid_dim(2),
          wl.block_dim(0), wl.block_dim(1), wl.block_dim(2), wl.dyn_shmem_size,
          strm, nullptr, reinterpret_cast<void **>(&config));
    }

    if (result != hcSuccess && result != hcErrorDeinitialized) {
      const char *msg = hcGetErrorName(result);
      std::ostringstream os;
      os << "HPCCLaunch Error: " << msg << "\n"
         << " grid=(" << wl.grid_dim(0) << "," << wl.grid_dim(1) << ","
         << wl.grid_dim(2) << "), "
         << " block=(" << wl.block_dim(0) << "," << wl.block_dim(1) << ","
         << wl.block_dim(2) << ")"
         << " dyn_smem_bytes=" << wl.dyn_shmem_size;
      std::string hpcc = m_->InspectSource("");
      if (hpcc.length() != 0) {
        os << "// func_name=" << func_name_ << "\n"
           << "// HPCC Source\n"
           << "// -----------\n"
           << hpcc;
      }
      TVM_FFI_THROW(InternalError) << os.str();
    }

    // Check for asynchronous HPCC errors that hcLaunchKernel's return value
    // does not capture (e.g. illegal memory access during kernel execution).
    // This matches the Cython backend's TILELANG_CHECK_LAST_ERROR macro.
    if (result == hcSuccess) {
      hcError_t last_err = hcPeekAtLastError();
      if (last_err != hcSuccess) {
        // Use driver API hcGetErrorName for the error name (hcGetErrorName
        // is not available in the hcruntime stub).
        const char *err_name = hcGetErrorName(last_err);
        const char *err_str = hcGetErrorString(last_err);
        // Clear the sticky error so subsequent HPCC calls are not poisoned.
        hcGetLastError();
        TVM_FFI_THROW(InternalError)
            << func_name_ << ": " << (err_name ? err_name : "unknown") << " - "
            << err_str;
      }
    }
  }

private:
  // internal module
  HPCCModuleNode *m_;
  // the resource holder
  ffi::ObjectPtr<ffi::Object> sptr_;
  // The name of the function.
  std::string func_name_;
  // Device function cache per device.
  // mark as mutable, to enable lazy initialization
  mutable std::array<hcFunction_t, kMaxNumGPUs> fcache_;
  // launch parameters configuration
  LaunchParamConfig launch_param_config_;
};

ffi::Optional<ffi::Function>
HPCCModuleNode::GetFunction(const ffi::String &name) {
  ffi::ObjectPtr<ffi::Object> sptr_to_self =
      ffi::GetObjectPtr<ffi::Object>(this);
  TVM_FFI_ICHECK_EQ(sptr_to_self.get(), this);
  auto opt_info = fmap_.Get(name);
  if (!opt_info.has_value())
    return ffi::Function();
  FunctionInfo info = opt_info.value();
  HPCCWrappedFunc f;
  f.Init(this, sptr_to_self, name, info->arg_types.size(),
         info->launch_param_tags);
  return PackFuncPackedArgAligned(f, info->arg_types);
}

ffi::Module HPCCModuleCreate(std::string data, std::string fmt,
                             ffi::Map<ffi::String, FunctionInfo> fmap,
                             std::string hpcc_source) {
  auto n = ffi::make_object<HPCCModuleNode>(data, fmt, fmap, hpcc_source);
  return ffi::Module(n);
}

ffi::Module HPCCModuleLoadFromBytes(const ffi::Bytes &bytes) {
  support::BytesInStream stream(bytes);
  std::string data;
  ffi::Map<ffi::String, FunctionInfo> fmap;
  std::string fmt;
  stream.Read(&fmt);
  TVM_FFI_ICHECK(stream.Read(&fmap));
  stream.Read(&data);
  return HPCCModuleCreate(data, fmt, fmap, std::string());
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("ffi.Module.load_from_bytes.hpcc",
                        HPCCModuleLoadFromBytes);
}
} // namespace runtime
} // namespace tvm
