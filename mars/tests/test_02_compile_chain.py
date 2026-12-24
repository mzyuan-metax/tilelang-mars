# Condition: real-card Mars GPU machine with HPCC SDK (HPCC_PATH, default /opt/hpcc).
# Compile-chain health probe: tilelang.compile -> TVM TIR -> hpcc codegen -> htcc
# device code -> module load, plus runtime-compile backend (hcrtc) and capability
# probes. Requires libmpi.so.40 on the loader path (run via run_all.sh).
# NOTE: HPCC_PATH must be exported BEFORE importing torch.
import os
import sys

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
if os.path.join(os.environ["HPCC_PATH"], "ompi", "lib") not in os.environ.get("LD_LIBRARY_PATH", ""):
    try:
        import ctypes

        ctypes.CDLL("libmpi.so.40")
    except OSError:
        import pytest

        pytest.skip(
            "libmpi.so.40 not loadable: start via run_all.sh or export "
            "LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH",
            allow_module_level=True,
        )

import pytest  # noqa: E402

import tilelang  # noqa: E402
import tilelang.language as T  # noqa: E402


def test_hcrtc_runtime_backend_loads():
    """Runtime-compile backend (hcrtc) library loads and reports a version."""
    from tilelang.contrib.hcrtc import get_hcrtc_version, _load_hcrtc_library

    lib = _load_hcrtc_library()
    assert lib is not None
    major, minor = get_hcrtc_version()
    assert (major, minor) >= (0, 0), f"unexpected hcrtc version: {major}.{minor}"


def test_capability_probes():
    """have_* capability probes respond with hpcc semantics."""
    from tvm.target import Target
    from tilelang.contrib import htcc

    target = Target({"kind": "hpcc", "mcpu": "htcore1000"})
    assert htcc.have_fp16("10.0") is True
    assert htcc.have_bf16("10.0") is True
    assert htcc.have_int8("10.0") is True
    assert htcc.have_tensorcore() is True
    assert htcc.have_hpccgraph() is True
    # hpcc semantics: TMA not exposed; PDL reported supported
    assert htcc.have_tma(target) is False
    assert htcc.have_pdl(target) is True


def test_compile_chain_produces_device_code():
    """Full chain: DSL prim_func -> TIR -> hpcc codegen -> htcc -> loadable module."""
    import torch  # imported after HPCC_PATH is set

    @T.prim_func
    def vector_add(
        A: T.Tensor((256,), "float32"),
        B: T.Tensor((256,), "float32"),
        C: T.Tensor((256,), "float32"),
    ):
        with T.Kernel(1, threads=64) as bx:
            for i in T.Parallel(256):
                C[i] = A[i] + B[i]

    kernel = tilelang.compile(
        vector_add,
        out_idx=[2],
        target={"kind": "hpcc", "mcpu": "htcore1000"},
    )
    src = kernel.get_kernel_source()
    assert src and len(src) > 0, "empty device source"

    a = torch.randn(256, device="cuda")
    b = torch.randn(256, device="cuda")
    c = kernel(a, b)
    torch.testing.assert_close(c, a + b, rtol=1e-4, atol=1e-4)


def test_compile_chain_hcrtc_execution_backend():
    """Same chain but forcing the hcrtc execution backend."""
    import torch

    @T.prim_func
    def vector_scale(
        A: T.Tensor((128,), "float32"),
        C: T.Tensor((128,), "float32"),
    ):
        with T.Kernel(1, threads=64) as bx:
            for i in T.Parallel(128):
                C[i] = A[i] * 2.0

    kernel = tilelang.compile(
        vector_scale,
        out_idx=[1],
        execution_backend="hcrtc",
        target={"kind": "hpcc", "mcpu": "htcore1000"},
    )
    a = torch.randn(128, device="cuda")
    c = kernel(a)
    torch.testing.assert_close(c, a * 2.0, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
