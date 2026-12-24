from __future__ import annotations
from pathlib import Path

import ctypes
import os


HCRTC_SUCCESS = 0


def _load_hcrtc_library() -> ctypes.CDLL:
    hpcc_path = os.environ.get("HPCC_PATH") or os.environ.get("HPCC_HOME")
    lib_path = os.path.join(hpcc_path, "lib", "libhcruntime.so") if hpcc_path else "libhcruntime.so"

    try:
        return ctypes.CDLL(lib_path)
    except OSError as error:
        raise ImportError(f"Failed to load HCRTC library: {lib_path}") from error


hcrtc = _load_hcrtc_library()

hcrtc.hcrtcGetErrorString.argtypes = [ctypes.c_int]
hcrtc.hcrtcGetErrorString.restype = ctypes.c_char_p

hcrtc.hcrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
hcrtc.hcrtcVersion.restype = ctypes.c_int

hcrtc.hcrtcCreateProgram.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
]
hcrtc.hcrtcCreateProgram.restype = ctypes.c_int

hcrtc.hcrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
hcrtc.hcrtcCompileProgram.restype = ctypes.c_int

hcrtc.hcrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
hcrtc.hcrtcGetProgramLogSize.restype = ctypes.c_int

hcrtc.hcrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
hcrtc.hcrtcGetProgramLog.restype = ctypes.c_int

hcrtc.hcrtcGetBitcodeSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
hcrtc.hcrtcGetBitcodeSize.restype = ctypes.c_int

hcrtc.hcrtcGetBitcode.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
hcrtc.hcrtcGetBitcode.restype = ctypes.c_int

hcrtc.hcrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
hcrtc.hcrtcDestroyProgram.restype = ctypes.c_int


def get_hcrtc_error_string(result: int) -> str:
    message = hcrtc.hcrtcGetErrorString(result)
    return message.decode("utf-8") if message else f"Unknown HCRTC error: {result}"


def get_hcrtc_version() -> tuple[int, int]:
    major = ctypes.c_int()
    minor = ctypes.c_int()
    result = hcrtc.hcrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    assert result == HCRTC_SUCCESS, f"Failed to get HCRTC version: {get_hcrtc_error_string(result)}"
    return major.value, minor.value


def compile_hpcc(
    code: str,
    options: str | list[str] | None = None,
    verbose: bool = False,
) -> bytes:
    """Compile HPCC code with HCRTC."""

    file_name = "tvm_kernels"
    # Template include dir differs by layout: installed wheel maps src/ under
    # the package (tilelang/src, see pyproject scikit-build mapping), while a
    # source checkout keeps it at the repo root. Prefer the package-local one
    # when present, else fall back to the repo-root one.
    _pkg_src = Path(__file__).resolve().parents[1] / "src"
    _repo_src = Path(__file__).resolve().parents[2] / "src"
    tilelang_include = _pkg_src if _pkg_src.is_dir() else _repo_src
    hpcc_include = Path(os.environ.get("HPCC_PATH", "/opt/hpcc")) / "include"
    final_options = ["-std=c++17", f"-I{tilelang_include}", f"-I{hpcc_include}"]

    if options:
        if isinstance(options, str):
            final_options.append(options)
        elif isinstance(options, list):
            final_options.extend(options)
        else:
            raise ValueError("options must be str or list of str")

    code_bytes = bytes(code, "utf-8")
    program = ctypes.c_void_p()

    result = hcrtc.hcrtcCreateProgram(ctypes.byref(program), code_bytes, bytes(file_name, "utf-8"), 0, None, None)
    assert result == HCRTC_SUCCESS, f"Failed to create program: {get_hcrtc_error_string(result)}"

    try:
        options_bytes = [bytes(option, "utf-8") for option in final_options]
        options_array = (ctypes.c_char_p * len(options_bytes))(*options_bytes) if options_bytes else None
        compile_result = hcrtc.hcrtcCompileProgram(program, len(options_bytes), options_array)

        if compile_result != HCRTC_SUCCESS:
            msg = f"{code}\nCompilation error:\n"
            if verbose:
                log_size = ctypes.c_size_t()
                result = hcrtc.hcrtcGetProgramLogSize(program, ctypes.byref(log_size))
                assert result == HCRTC_SUCCESS, f"Failed to get program log size: {get_hcrtc_error_string(result)}"
                log_buffer = ctypes.create_string_buffer(log_size.value)
                result = hcrtc.hcrtcGetProgramLog(program, log_buffer)
                assert result == HCRTC_SUCCESS, f"Failed to get program log: {get_hcrtc_error_string(result)}"
                msg += f"{log_buffer.value.decode('utf-8')}\n"
            else:
                msg += "Turn on verbose to see the full compilation log."
            msg += f"\nOptions: {' '.join(final_options)}\n"
            raise RuntimeError(msg)

        bitcode_size = ctypes.c_size_t()
        result = hcrtc.hcrtcGetBitcodeSize(program, ctypes.byref(bitcode_size))
        assert result == HCRTC_SUCCESS, f"Failed to get bitcode size: {get_hcrtc_error_string(result)}"

        result_buffer = ctypes.create_string_buffer(bitcode_size.value)
        result = hcrtc.hcrtcGetBitcode(program, result_buffer)
        assert result == HCRTC_SUCCESS, f"Failed to get bitcode: {get_hcrtc_error_string(result)}"

        return result_buffer.raw

    finally:
        result = hcrtc.hcrtcDestroyProgram(ctypes.byref(program))
        assert result == HCRTC_SUCCESS, f"Failed to destroy program: {get_hcrtc_error_string(result)}"
