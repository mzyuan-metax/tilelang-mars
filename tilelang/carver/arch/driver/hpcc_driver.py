from __future__ import annotations
import ctypes
import sys

try:
    import torch.cuda._CudaDeviceProperties as _HpccDeviceProperties
except ImportError:
    _HpccDeviceProperties = type("DummyHpccDeviceProperties", (), {})


class hpccDeviceAttrNames:
    r"""
    refer to mars HPCC / MC Runtime API definitions.
    """

    hpccDevAttrMaxThreadsPerBlock: int = 1
    hpccDevAttrMaxSharedMemoryPerBlock: int = 8
    hpccDevAttrMaxRegistersPerBlock: int = 12
    hpccDevAttrMultiProcessorCount: int = 16
    hpccDevAttrMaxSharedMemoryPerMultiprocessor: int = 81
    hpccDevAttrMaxPersistingL2CacheSize: int = 108


def get_hpcc_device_properties(device_id: int = 0) -> _HpccDeviceProperties | None:
    try:
        import torch.cuda

        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(torch.device(device_id))
    except ImportError:
        return None


def get_device_name(device_id: int = 0) -> str | None:
    prop = get_hpcc_device_properties(device_id)
    if prop:
        return prop.name


def get_shared_memory_per_block(device_id: int = 0, format: str = "bytes") -> int | None:
    assert format in ["bytes", "kb", "mb"], "Invalid format. Must be one of: bytes, kb, mb"
    shared_mem = get_device_attribute(hpccDeviceAttrNames.hpccDevAttrMaxSharedMemoryPerBlock, device_id)
    if shared_mem is None:
        raise RuntimeError("Failed to get device properties via libhcruntime.so.")

    shared_mem = int(shared_mem)
    if format == "bytes":
        return shared_mem
    elif format == "kb":
        return shared_mem // 1024
    elif format == "mb":
        return shared_mem // (1024 * 1024)
    else:
        raise RuntimeError("Invalid format. Must be one of: bytes, kb, mb")


def get_device_attribute(attr: int, device_id: int = 0) -> int | None:
    try:
        if sys.platform == "win32":
            libhcruntime = ctypes.windll.LoadLibrary("hcruntime64.dll")
        else:
            libhcruntime = ctypes.cdll.LoadLibrary("libhcruntime.so")

        value = ctypes.c_int()

        hcDeviceGetAttribute = libhcruntime.hcDeviceGetAttribute
        hcDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        hcDeviceGetAttribute.restype = ctypes.c_int

        ret = hcDeviceGetAttribute(ctypes.byref(value), attr, device_id)
        if ret != 0:
            raise RuntimeError(f"hcDeviceGetAttribute failed with error {ret}")

        return value.value
    except Exception as e:
        print(f"Error getting device attribute: {str(e)}")
        return None


def get_max_dynamic_shared_size_bytes(device_id: int = 0, format: str = "bytes") -> int | None:
    assert format in ["bytes", "kb", "mb"], "Invalid format. Must be one of: bytes, kb, mb"
    shared_mem = get_device_attribute(hpccDeviceAttrNames.hpccDevAttrMaxSharedMemoryPerMultiprocessor, device_id)
    if shared_mem is None:
        return None
    if format == "bytes":
        return shared_mem
    elif format == "kb":
        return shared_mem // 1024
    elif format == "mb":
        return shared_mem // (1024 * 1024)
    else:
        raise RuntimeError("Invalid format. Must be one of: bytes, kb, mb")


def get_persisting_l2_cache_max_size(device_id: int = 0) -> int | None:
    prop = get_device_attribute(hpccDeviceAttrNames.hpccDevAttrMaxPersistingL2CacheSize, device_id)
    return prop


def get_num_sms(device_id: int = 0) -> int:
    num_sms = get_device_attribute(hpccDeviceAttrNames.hpccDevAttrMultiProcessorCount, device_id)
    if num_sms is None:
        raise RuntimeError("Failed to get device properties via libhcruntime.so.")
    return num_sms


def get_registers_per_block(device_id: int = 0) -> int | None:
    prop = get_device_attribute(
        hpccDeviceAttrNames.hpccDevAttrMaxRegistersPerBlock,
        device_id,
    )
    return prop
