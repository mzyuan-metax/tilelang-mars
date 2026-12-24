# Condition: real-card Mars GPU machine with HPCC SDK (HPCC_PATH, default /opt/hpcc).
# Representative kernel end-to-end validation: TileLang DSL -> TVM TIR -> hpcc
# codegen -> htcc -> Mars GPU execution, compared against torch references.
# Coverage: elementwise add (f32), GEMM (f32), GEMM (f16 tensor-core path),
# row reduction sum, dtype cast (f16 -> f32).
# Requires libmpi.so.40 on the loader path (run via run_all.sh).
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


@tilelang.jit
def elementwise_add(A, B, block_M, block_N, threads):
    M, N = T.const("M, N")
    A: T.Tensor((M, N), "float32")
    B: T.Tensor((M, N), "float32")
    C = T.empty((M, N), "float32")
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
        A_shared = T.alloc_shared((block_M, block_N), "float32")
        B_shared = T.alloc_shared((block_M, block_N), "float32")
        C_local = T.alloc_fragment((block_M, block_N), "float32")
        C_shared = T.alloc_shared((block_M, block_N), "float32")
        T.copy(A[by * block_M, bx * block_N], A_shared)
        T.copy(B[by * block_M, bx * block_N], B_shared)
        for local_y, local_x in T.Parallel(block_M, block_N):
            C_local[local_y, local_x] = A_shared[local_y, local_x] + B_shared[local_y, local_x]
        T.copy(C_local, C_shared)
        T.copy(C_shared, C[by * block_M, bx * block_N])
    return C


@tilelang.jit
def matmul(A, B, block_M, block_N, block_K, dtype, accum_dtype):
    M, N, K = T.const("M, N, K")
    A: T.Tensor((M, K), dtype)
    B: T.Tensor((K, N), dtype)
    C = T.empty((M, N), dtype)
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
        A_shared = T.alloc_shared((block_M, block_K), dtype)
        B_shared = T.alloc_shared((block_K, block_N), dtype)
        C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
            T.copy(A[by * block_M, k * block_K], A_shared)
            T.copy(B[k * block_K, bx * block_N], B_shared)
            T.gemm(A_shared, B_shared, C_local)
        T.copy(C_local, C[by * block_M, bx * block_N])
    return C


@tilelang.jit
def row_sum(A, block_N, threads):
    M, N = T.const("M, N")
    A: T.Tensor((M, N), "float32")
    B = T.empty((M,), "float32")
    with T.Kernel(M, threads=threads) as bx:
        A_shared = T.alloc_shared((block_N,), "float32")
        A_local = T.alloc_fragment((block_N,), "float32")
        out_local = T.alloc_fragment((1,), "float32")
        T.clear(out_local)
        for k in T.serial(T.ceildiv(N, block_N)):
            T.copy(A[bx, k * block_N], A_shared)
            for i in T.Parallel(block_N):
                A_local[i] = A_shared[i]
            T.reduce_sum(A_local, out_local, clear=False)
        T.copy(out_local, B[bx])
    return B


@tilelang.jit
def cast_f16_to_f32(A, block_N, threads):
    N = T.const("N")
    A: T.Tensor((N,), "float16")
    B = T.empty((N,), "float32")
    with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bx:
        for i in T.Parallel(block_N):
            idx = bx * block_N + i
            B[idx] = T.Cast("float32", A[idx])
    return B


def test_elementwise_add_f32():
    import torch

    M = N = 512
    a = torch.randn(M, N, device="cuda")
    b = torch.randn(M, N, device="cuda")
    out = elementwise_add(a, b, block_M=32, block_N=32, threads=128)
    torch.testing.assert_close(out, a + b, rtol=1e-4, atol=1e-4)


def test_matmul_f32():
    # NOTE: the hpcc backend registers only the "hpcc.mma" GEMM implementation,
    # so float32 T.gemm lowers to the tensor-core TF32 path (no SIMT f32 GEMM).
    # Accuracy is therefore TF32-level (~1e-2 relative at K=256); the oracle is
    # a CPU float64 reference with TF32-appropriate tolerances.
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False  # oracle side stays true-fp32/fp64-clean
    M = N = K = 256
    a = torch.randn(M, K, device="cuda")
    b = torch.randn(K, N, device="cuda")
    out = matmul(a, b, block_M=64, block_N=64, block_K=32, dtype="float32", accum_dtype="float32")
    ref = (a.double() @ b.double()).float()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-1)


def test_matmul_f16_tensorcore():
    import torch

    M = N = K = 256
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    out = matmul(a, b, block_M=64, block_N=64, block_K=32, dtype="float16", accum_dtype="float32")
    ref = (a.float() @ b.float()).half()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


def test_row_sum_reduction():
    import torch

    M, N = 64, 1024
    a = torch.randn(M, N, device="cuda")
    out = row_sum(a, block_N=256, threads=128)
    torch.testing.assert_close(out, a.sum(dim=1), rtol=1e-3, atol=1e-3)


def test_cast_f16_to_f32():
    import torch

    N = 1024
    a = torch.randn(N, device="cuda", dtype=torch.float16)
    out = cast_f16_to_f32(a, block_N=256, threads=128)
    torch.testing.assert_close(out, a.float(), rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
