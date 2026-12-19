#include <tvm/target/target.h>
#include <tvm/target/target_kind.h>

namespace tvm {

namespace refl = ffi::reflection;

std::string ExtractStringWithPrefix(const std::string &str,
                                    const std::string &prefix) {
  if (str.find(prefix) != 0)
    return "";
  std::size_t pos = prefix.length();
  while (pos < str.length() &&
         (std::isdigit(str[pos]) || std::isalpha(str[pos]))) {
    ++pos;
  }
  return str.substr(prefix.length(), pos - prefix.length());
}

void CheckOrSetAttr(ffi::Map<ffi::String, ffi::Any> *attrs,
                    const ffi::String &name, const ffi::String &value) {
  auto iter = attrs->find(name);
  if (iter == attrs->end()) {
    attrs->Set(name, value);
  } else {
    auto str = (*iter).second.try_cast<ffi::String>();
    TVM_FFI_CHECK(str && str.value() == value, ValueError)
        << "Expects \"" << name << "\" to be \"" << value
        << "\", but gets: " << (*iter).second;
  }
}

/*!
 * \brief Update the attributes in the LLVM HPCC target.
 * \param target The Target to update
 * \return The updated attributes
 */
ffi::Map<ffi::String, ffi::Any>
UpdateHPCCAttrs(ffi::Map<ffi::String, ffi::Any> target) {
  CheckOrSetAttr(&target, "mtriple", "htc-mars-hpcchca");
  // Update -mcpu=htcore1000
  std::string arch = "htcore1000";
  if (target.count("mcpu")) {
    ffi::String mcpu = Downcast<ffi::String>(target.at("mcpu"));
    arch = ExtractStringWithPrefix(mcpu, "htcore");
    TVM_FFI_CHECK(!arch.empty(), ValueError)
        << "HPCC target gets an invalid HTCORE version: -mcpu=" << mcpu;
  } else {
    if (auto f_get_hpcc_arch =
            tvm::ffi::Function::GetGlobal("tvm_callback_hpcc_get_arch")) {
      arch = (*f_get_hpcc_arch)().cast<std::string>();
    }
    target.Set("mcpu", ffi::String(arch));
  }

  return target;
}

TVM_REGISTER_TARGET_KIND("hpcc", kDLHPCC)
    .add_attr_option<ffi::String>("mcpu")
    .add_attr_option<ffi::String>("mtriple")
    .add_attr_option<ffi::Array<ffi::String>>("mattr")
    .add_attr_option<int64_t>("max_num_threads", refl::DefaultValue(1024))
    .add_attr_option<int64_t>("max_threads_per_block", refl::DefaultValue(1024))
    .add_attr_option<int64_t>("max_shared_memory_per_block",
                              refl::DefaultValue(65536))
    .add_attr_option<int64_t>("thread_warp_size", refl::DefaultValue(64))
    .add_attr_option<int64_t>("max_local_memory_per_block",
                              refl::DefaultValue(4095))
    .set_default_keys({"hpcc", "gpu"})
    .set_target_canonicalizer(UpdateHPCCAttrs);

} // namespace tvm
