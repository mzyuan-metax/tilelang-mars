from __future__ import annotations

from tvm.target import Target

from tilelang.backend.device_codegen import DeviceCodegen, global_func_device_codegen, register_device_codegen


def _is_plain_hpcc_target(target: Target) -> bool:
    return target.kind.name == "hpcc"


register_device_codegen(
    "hpcc",
    DeviceCodegen(
        "hpcc",
        build=global_func_device_codegen("target.build.tilelang_hpcc"),
        build_without_compile=global_func_device_codegen("target.build.tilelang_hpcc_without_compile"),
        supports_target=_is_plain_hpcc_target,
    ),
    override=True,
)
