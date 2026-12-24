# tilelang-mars 完整操作提示词

> 结构化操作文档（环境检测 → 获取源码 → 编译 → 安装 → 运行验证/Demo）。
> 精简可复制版见仓库 README「提示词」节；本文是完整版与约束说明。

## 0. 前置条件

- Linux x86_64；Python ≥ 3.10（实测 3.12）
- CMake ≥ 3.26.1、Ninja、C/C++ 编译器（gcc ≥ 11）
- HPCC SDK（`HPCC_PATH`，默认 `/opt/hpcc`）：
  - `bin/hpccinfo`（设备架构探测）
  - `htgpu_llvm/bin/htcc`（设备编译）
  - `lib/libhcruntime.so`（运行时）
  - `ompi/lib/libmpi.so.40`（**tilelang import 硬依赖**，`LD_LIBRARY_PATH` 须包含）
- Mars GPU（真卡验证用；经 `CUDA_VISIBLE_DEVICES` 选择）
- 子模块：仅需 `3rdparty/tvm`（`USE_HPCC=1` 构建；cutlass/composable_kernel 仅 cuda/rocm 后端需要）

## 1. 环境检测

```bash
# SDK 与设备探测
ls "$HPCC_PATH/bin/hpccinfo" "$HPCC_PATH/htgpu_llvm/bin/htcc" "$HPCC_PATH/lib/libhcruntime.so"
"$HPCC_PATH/bin/hpccinfo"            # 输出 Name: HTCORE1000/1500/1600
ht-smi | tail -12                    # GPU 空闲确认（共享机先排队）
# MPI 运行依赖
ls "$HPCC_PATH/ompi/lib/libmpi.so.40"
```

## 2. 获取源码

```bash
git clone https://github.com/mzyuan-metax/tilelang-mars.git
cd tilelang
git submodule update --init --recursive --depth 1 3rdparty/tvm
```

## 3. 编译（wheel）

```bash
# 构建依赖预装（scikit-build-core、cmake、ninja、wheel、packaging）后：
# 注意：构建树应无 .git（源码导出/解包），否则版本号会追加 git 标签
USE_HPCC=1 python3 -m build -w --no-isolation -Cwheel.py-api=cp39
# 产物：dist/tilelang-<VERSION 文件原文>-cp39-abi3-linux_x86_64.whl
```

约束：
- `USE_HPCC=1` 选 backend；**勿**同时设 `USE_CUDA`/`USE_ROCM`。
- 离线机构建：`--no-isolation` + 构建依赖预装。
- 开发态可 `USE_HPCC=1 cmake -B build -G Ninja && ninja -C build` 快速验证（.so 在 build/）。
- 首次全量构建较重（TVM 随树构建，数十分钟级）；建议限核降优先级
  （如 `taskset -c 0-7 nice -n 10`，`-j` 相应调低）。

## 4. 安装

```bash
# 运行依赖（离线真机用 wheelhouse）
WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh
# 或手工：pip install dist/tilelang-*.whl 及 mars/requirements.txt 所列依赖

# 运行环境（每个 shell）
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
```

注意：`HPCC_PATH` 必须在 `import torch` **之前**生效（mars 版 torch 以
`USE_HPCC = bool(os.getenv("HPCC_PATH"))` 门控）；脚本化场景由
`mars/tests/run_all.sh` 统一在进程启动前 export。

## 5. 运行验证 / Demo

```bash
# 一键功能测试（真卡；共享机配合 GPU 锁排队）
flock -w 7200 /path/to/.gpu-test.lock \
  env PYTHON=/path/to/venv/bin/python CUDA_VISIBLE_DEVICES=1 \
  bash mars/tests/run_all.sh
```

最小冒烟：

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
python -c "import tilelang; import tilelang.hpcc; print(tilelang.__version__)"
```

最小 kernel（DSL → TIR → htcc → Mars GPU）：

```python
import torch
import tilelang
import tilelang.language as T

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

a = torch.randn(1024, 1024, device="cuda")
b = torch.randn(1024, 1024, device="cuda")
out = elementwise_add(a, b, block_M=32, block_N=32, threads=128)
torch.testing.assert_close(out, a + b, rtol=1e-4, atol=1e-4)
```

## 6. 约束与已知边界

- **禁止**从 SDK 随附预编译 wheel 回填 `backend.py`（其属更晚的 backend 注册重构，
  依赖的 `tilelang.backend.module` 在本树不存在；本树用
  `tilelang/hpcc/codegen.py` 的 `register_device_codegen("hpcc", ...)` 机制，功能自洽）。
- `USE_HPCC` 构建不含 cuda/rocm 后端能力（相关探测函数按 hpcc 语义返回）。
- 量化 kernel 未专项验证/未基准（如实标注）。
- torch 原生算子 oracle 对拍注意 TF32 伪差（`torch.backends.cuda.matmul.allow_tf32=False`）。
- 构建产物不入库（`.gitignore` 已覆盖 build/dist/wheelhouse/`__pycache__`）。
- 版本口径：`VERSION` 文件原文即分发版本；构建树无 `.git` 时不追加后缀。
