# 算子 / 编译链覆盖清单（tilelang-mars）

> 覆盖类别：算子/kernel + 编译链（本项目为 DSL 编译器，无独立算子库面；
> 「算子」= 代表性 kernel 全链验证 + 上下游算子测试面）。
>
> **覆盖率总结**：
> - 端到端 kernel / 编译链验证矩阵：**7/7 通过（100%）**——真卡 Mars GPU，
>   DSL→TVM TIR→htcc→设备执行 全链，vs torch/CPU-fp64 参考对拍。
> - 上下游测试面：tileops-mars 算子套件 **271 passed** / 1 xfailed / 1 xpassed
>   （既有实测 + 本次复跑一致）；上游 tilelang 测试套件 hpcc 可跑面本次合计
>   **384 passed / 1 skipped**（host 侧 96 + layout 270 + gemm kernel 17 + 1 skip）。
> - 含不支持项的全矩阵：**11/17（64.7%）**（不支持项逐条含原因，见末节）。
>
> 测试代码：`mars/tests/`（一键运行 `bash mars/tests/run_all.sh`）。
> 复现条件：真卡 Mars GPU + HPCC SDK（`HPCC_PATH`）+ tilelang hpcc 构建 + 运行栈
> （见 `mars/requirements.txt`）；`HPCC_PATH` 须先于 `import torch` 生效。

## 支持清单（逐项验证）

### A. 端到端 kernel 验证（`mars/tests/test_03_kernels.py`，真卡）

| # | kernel | 说明 | 验证方式 / 结果 |
|---|---|---|---|
| 1 | elementwise add (f32) | shared memory + fragment + copy 全形态 | vs `a+b`（torch），rtol/atol 1e-4 ✅ |
| 2 | GEMM f32 | `T.gemm` float32（Tensor Core TF32 路径，fp32 累加） | vs CPU float64 参考，TF32 级容差（rtol 1e-2 / atol 1e-1）✅ |
| 3 | GEMM f16 | `T.gemm` float16 输入、fp32 累加（Tensor Core） | vs fp32 参考转 f16，rtol/atol 1e-2 ✅ |
| 4 | 行归约 sum | `T.reduce_sum` + 分块 serial 循环 | vs `a.sum(dim=1)`，rtol/atol 1e-3 ✅ |
| 5 | dtype cast f16→f32 | `T.Cast` 逐元素 | vs `a.float()`，逐位一致 ✅ |

### B. 编译链健康验证（`mars/tests/test_02_compile_chain.py`，真卡）

| # | 项 | 说明 | 验证方式 / 结果 |
|---|---|---|---|
| 6 | tvm_ffi 执行后端全链 | DSL→TIR→hpcc codegen→htcc→加载执行 | vector add kernel vs torch ✅ |
| 7 | hcrtc 执行后端全链 | 运行时编译后端（hcrtc API） | vector scale kernel vs torch ✅（修复 include 路径后，见 AGENTS.md 已知问题） |

### C. 上下游测试面

| # | 面 | 说明 | 结果 |
|---|---|---|---|
| 8 | tileops-mars 算子套件 | 下游消费方：`test_binary_arith` + `test_argreduce`（本仓 wheel 支撑） | **271 passed** / 1 xfailed / 1 xpassed（既有实测；本次复跑确认，见 AGENTS.md §6） |
| 9 | 上游 host 侧测试面 | `testing/python/{test_version_provider,arith,utils}` | **96 passed**（本次，hpcc 环境） |
| 10 | 上游 layout 推理测试面 | `testing/python/layout`（10 文件） | **270 passed / 1 skipped**（本次） |
| 11 | 上游 gemm kernel 测试面 | `testing/python/kernel/test_tilelang_kernel_gemm.py`（17 用例，f16/bf16/f32/i8/f64 × 布局） | **17 passed**（本次，hpcc 真卡） |

## 不支持 / 未覆盖清单（逐条含原因）

| # | 项 | 原因（具体） |
|---|---|---|
| 1 | 量化 GEMM（INT4/AWQ/GPTQ 等） | 有意裁剪：非本次功能测试重点，未专项验证/未基准（如实标注） |
| 2 | FP8 / MX 格式（MXFP8 等）kernel | 硬件门控：本平台 GPU 无 FP8 硬件支持 |
| 3 | TMA / 批量异步拷贝路径 | 编译器缺口：`have_tma` 按 hpcc 语义返回 False（TMA 接口未对本栈暴露） |
| 4 | WGMMA / warp-specialization 路径 | 硬件门控：WGMMA 为特定 GPU 架构专属特性，本平台不适用 |
| 5 | SIMT f32 GEMM 高精度路径 | 上游未实现：hpcc 后端仅注册 `"hpcc.mma"` 一种 gemm 实现（`tilelang/hpcc/op/gemm/__init__.py`），float32 `T.gemm` 一律走 Tensor Core TF32 路径——精度为 TF32 级（实测 K=256 时 vs fp64 最大绝对偏差 ~0.057），无 fp32-SIMT 回退 |
| 6 | cuda/rocm 后端能力（TMA/PDL 探测的 cuda 语义等） | 有意裁剪：`USE_HPCC=1` 构建不含 cuda/rocm 后端，相关探测函数按 hpcc 语义返回 |

## 备注

- 覆盖类别判定：本项目涉及「算子/kernel + 编译链」与「函数 API」两类；无 CLI、
  无服务 API、无 Web 界面，故不建对应清单文件。
- torch 原生算子 oracle 注意 TF32 伪差：本清单对拍一律以 CPU float64 参考或显式
  关闭 TF32 的 torch 为 oracle。
