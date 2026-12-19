/*!
 * \file hpcc_runtime.cc
 * \brief HPCC L2 persisting cache access policy window helpers.
 */

#include "hpcc_runtime.h"

#include "hpcc_common.h"

#include <cstring>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>

namespace tvm {
namespace tl {

namespace {

thread_local size_t __tl_prev_persisting_l2_cache_size = 0;
thread_local bool __tl_prev_persisting_l2_cache_saved = false;

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def_packed(
          tvm_hpcc_stream_set_access_policy_window,
          [](ffi::PackedArgs args, ffi::Any *ret) {
            TVM_FFI_ICHECK(args.size() >= 2)
                << "Expected at least base_ptr and num_bytes";

            void *base_ptr = args[0].cast<void *>();
            size_t num_bytes = static_cast<size_t>(args[1].cast<int64_t>());
            float hit_ratio = 0.8f;
            if (args.size() >= 3) {
              hit_ratio = static_cast<float>(args[2].cast<double>());
            }
            hcStream_t stream = nullptr;
            if (args.size() >= 4) {
              stream = reinterpret_cast<hcStream_t>(args[3].cast<void *>());
            }
            size_t l2_limit_bytes = num_bytes;
            if (args.size() >= 5) {
              l2_limit_bytes = static_cast<size_t>(args[4].cast<int64_t>());
            }

            int device_id = 0;
            HPCC_CALL(hcGetDevice(&device_id));
            int max_persisting = 0;
            hcError_t attrib_err = hcDeviceGetAttribute(
                &max_persisting, hcDeviceAttributeMaxPersistingL2CacheSize,
                device_id);
            if (attrib_err == hcSuccess && max_persisting > 0 &&
                l2_limit_bytes > static_cast<size_t>(max_persisting)) {
              l2_limit_bytes = static_cast<size_t>(max_persisting);
            }

            size_t init_persisting_l2_cache_size = 0;
            hcError_t limit_get_err = hcDeviceGetLimit(
                &init_persisting_l2_cache_size, hcLimitPersistingL2CacheSize);
            if (limit_get_err == hcSuccess) {
              __tl_prev_persisting_l2_cache_size =
                  init_persisting_l2_cache_size;
              __tl_prev_persisting_l2_cache_saved = true;
              hcDeviceSetLimit(hcLimitPersistingL2CacheSize, l2_limit_bytes);
            }

            hcStreamAttrValue stream_attribute;
            std::memset(&stream_attribute, 0, sizeof(stream_attribute));
            stream_attribute.accessPolicyWindow.base_ptr = base_ptr;
            stream_attribute.accessPolicyWindow.num_bytes = l2_limit_bytes;
            stream_attribute.accessPolicyWindow.hitRatio = hit_ratio;
            stream_attribute.accessPolicyWindow.hitProp =
                hcAccessPropertyPersisting;
            stream_attribute.accessPolicyWindow.missProp =
                hcAccessPropertyStreaming;

            hcStreamSetAttribute(stream, hcStreamAttributeAccessPolicyWindow,
                                 &stream_attribute);
            *ret = 0;
          })
      .def_packed(
          tvm_hpcc_stream_reset_access_policy_window,
          [](ffi::PackedArgs args, ffi::Any *ret) {
            hcStream_t stream = nullptr;
            if (args.size() >= 1) {
              stream = reinterpret_cast<hcStream_t>(args[0].cast<void *>());
            }

            hcStreamAttrValue stream_attribute;
            std::memset(&stream_attribute, 0, sizeof(stream_attribute));
            stream_attribute.accessPolicyWindow.num_bytes = 0;
            hcStreamSetAttribute(stream, hcStreamAttributeAccessPolicyWindow,
                                 &stream_attribute);
            // On some HPCC devices, hcCtxResetPersistingL2Cache is not
            // supported and returns hcErrorNotSupported or hcErrorInvalidValue.
            // We can safely ignore it.
            hcCtxResetPersistingL2Cache();

            if (__tl_prev_persisting_l2_cache_saved) {
              hcDeviceSetLimit(hcLimitPersistingL2CacheSize,
                               __tl_prev_persisting_l2_cache_size);
              __tl_prev_persisting_l2_cache_saved = false;
            }
            *ret = 0;
          });
}

} // namespace tl
} // namespace tvm
