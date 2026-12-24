# 函数 API 覆盖清单（tilelang-mars）

> 覆盖类别：函数 API（tilelang 公开 API 面：编译入口 / JIT / 语言原语 / 执行后端 /
> 后端注册与目标解析）。分母为**策展的用户可见 API 面**（上游 `tilelang.language`
> 共 614 个导出，其中大部分为 dtype 变体 / TVM 内部 plumbing，不逐项计入）。
>
> **覆盖率 = 支持数 /（支持 + 不支持）= 25 / 28 = 89.3%**
> （支持 = 本次功能测试或既有套件实证；不支持项逐条含原因；
> 「已实现未验证」项单列，不计入覆盖率分子分母，保持透明。）
>
> 测试代码：`mars/tests/`（一键 `bash mars/tests/run_all.sh`）；
> 上游套件 hpcc 可跑面间接覆盖项见 AGENTS.md §6。

## 支持清单（25 项，逐项验证）

### 编译 / JIT 入口

| # | API | 说明 | 验证 |
|---|---|---|---|
| 1 | `tilelang.compile` | PrimFunc → JITKernel（out_idx/target/execution_backend/pass_configs） | test_02（tvm_ffi 与 hcrtc 两后端）✅ |
| 2 | `tilelang.jit` | 装饰器形态（T.const 符号形状 + 参数化编译） | test_03（5 kernel）✅ |
| 3 | `JITKernel.__call__` / `run_once` | 张量调用执行 | test_02/03 ✅ |
| 4 | `JITKernel.get_kernel_source` | 取设备源码（htcc 输入） | test_02 ✅ |

### 语言原语（`tilelang.language`，hpcc 方言）

| # | API | 说明 | 验证 |
|---|---|---|---|
| 5 | `tilelang.language` 门面 | `__tilelang_dialect__ == "hpcc"`（hpcc 可用时自动切换） | test_01/03 ✅ |
| 6 | `T.prim_func` | TIR PrimFunc 构造 | test_02 ✅ |
| 7 | `T.Kernel` | grid/threads kernel 框架 | test_02/03 ✅ |
| 8 | `T.const` / `T.Tensor` / `T.empty` | 符号形状 / 张量参数 / 输出张量 | test_02/03 ✅ |
| 9 | dtype 别名（float16/float32/bfloat16/int8…） | 类型参数面 | f16/f32 本次实证；bf16/i8 经上游 gemm 套件（见 AGENTS.md §6）✅ |
| 10 | `T.alloc_shared` | shared memory 分配 | test_03 ✅ |
| 11 | `T.alloc_fragment` | fragment（寄存器）分配 | test_03 ✅ |
| 12 | `T.copy` | 全局↔shared↔fragment 拷贝 | test_03 ✅ |
| 13 | `T.clear` | fragment 清零 | test_03 ✅ |
| 14 | `T.gemm` | shared×shared→fragment MMA（f16/f32） | test_03 ✅ |
| 15 | `T.reduce_sum` | fragment 归约 | test_03 ✅ |
| 16 | `T.Parallel` | 并行循环 | test_02/03 ✅ |
| 17 | `T.serial` | 串行循环 | test_03 ✅ |
| 18 | `T.Pipelined` | 软件流水线（num_stages） | test_03 ✅ |
| 19 | `T.Cast` | 类型转换 | test_03 ✅ |

### 执行后端

| # | API | 说明 | 验证 |
|---|---|---|---|
| 20 | `execution_backend="tvm_ffi"`（auto 默认） | 运行时模块执行 | test_02 ✅ |
| 21 | `execution_backend="hcrtc"` | 运行时编译后端（hcrtc API） | test_02 ✅（修复 include 路径后） |

### 后端注册 / 目标 / 设备探测

| # | API | 说明 | 验证 |
|---|---|---|---|
| 22 | `register_device_codegen("hpcc")` / `resolve_device_codegen` | 与 cuda/rocm/metal 同款后端注册机制 | test_01 ✅ |
| 23 | `determine_target("auto")` | 自动解析为 hpcc 目标（mcpu=htcore1000，triple=htc-mars-hpcchca，warp=64） | test_01 ✅ |
| 24 | `get_hpcc_arch`（hpccinfo 探测） | 设备架构探测（HTCORE 系列名） | test_01 ✅ |
| 25 | `have_*` 能力探测族 | have_fp16/bf16/int8/tensorcore/hpccgraph/tma/pdl（hpcc 语义） | test_02 ✅ |

## 不支持清单（3 项，逐条含原因）

| # | API | 原因（具体） |
|---|---|---|
| 1 | `execution_backend="nvrtc"` | 有意裁剪/编译器缺口：hpcc 栈无 NVRTC 等价物；本栈运行时编译后端为 hcrtc（项 21） |
| 2 | `execution_backend="cutedsl"` | 有意裁剪：NVIDIA CUTLASS CuTe DSL 专属后端，不面向 Mars 栈 |
| 3 | cuda/rocm 专属语言扩展（`tilelang.cuda.language` 等） | 有意裁剪：`USE_HPCC=1` 构建不含 cuda/rocm 后端；`tilelang.language` 门面在 hpcc 环境自动切换 hpcc 方言 |

## 已实现未验证（单列，不计入覆盖率）

| API | 状态说明 |
|---|---|
| `tilelang.par_compile` | 并行编译入口；实现存在，本次未演练 |
| `tilelang.autotune` / autotuner | 自动调优；实现存在（上游 examples 有 autotune 示例），本次未演练 |
| `JITKernel.export_library` / `export_sources` / `get_host_source` | 导出接口；实现存在，本次未演练 |
| `JITKernel.get_profiler`（do_bench） | 性能剖析入口；实现存在，本次未开展专项基准（如实标注） |
| `T.alloc_var` / `T.unroll` / `T.Vectorized` | 语言原语；实现存在，本次未演练 |
| `T.atomic_add` 等原子操作 / `shfl_*` warp 原语 | 实现存在（tileops 归约套件间接覆盖部分归约路径），本次未专项对拍 |
| `T.gemm_sp`（稀疏 GEMM） | hpcc 实现已注册（`"hpcc.GemmSPMMA"`，`tilelang/hpcc/op/gemm_sp/`），本次未验证 |
| `execution_backend="torch"` / `"cython"` | 适配器存在（cython 适配器含 hpcc 分支），本次未演练 |
| `tilelang.Carver` carve-out 流程 | hpcc 设备属性驱动在树（`tilelang/carver/arch/driver/hpcc_driver.py`），完整 carve-out 流程本次未演练 |
| `tilelang.env` 缓存开关（enable/disable_cache） | 导入与缓存机制被测试间接触发，开关 API 未专项验证 |

## 备注

- 无 CLI / 服务 API / Web 界面，不建对应清单文件。
- 上游 `tilelang.testing.requires_cuda` 将 hpcc 视为 CUDA-like 目标
  （`tilelang/testing/__init__.py`），上游 gemm kernel 套件因此在 hpcc 环境可跑
  （本次实测，见 AGENTS.md §6）。
