# tilelang-mars

[English](README.md)

## 1. 概述

1. **TileLang** 是面向高性能 GPU kernel 的简洁 DSL：Pythonic 语法 + TVM 编译
   基础设施，用于编写 tile 级并行算子（GEMM、FlashAttention、LinearAttention
   等）并编译为设备代码。
2. 本仓是 TileLang 的 **Mars HTHPCC（hpcc）源码移植版**：提供 `tilelang.hpcc`
   后端（TileLang DSL → TVM TIR → HPCC 设备代码，经 `htcc` 编译为可在 Mars GPU
   上运行的 kernel），并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[tile-ai/tilelang](https://github.com/tile-ai/tilelang)（MIT）。
> 上游 README 备份：[mars/README.orig.md](mars/README.orig.md)。

### 版本

| 分支 | 上游版本 | 状态 | 要点 |
|---|---|---|---|
| `main` | 0.1.13 | ✅ 真卡验证 | 唯一版本线：`tilelang.hpcc` 后端 + 源码构建 wheel |

> 版本口径与 mars 版本标识见 [AGENTS.md](AGENTS.md)。

## 2. 特性

**支持**：
1. `tilelang.hpcc` 后端：与 cuda/rocm/metal 同款的 `register_device_codegen`
   机制注册，功能自洽；
2. 编译链 `htcc`（SDK `htgpu_llvm`）+ `hc_runtime`；运行时编译后端（hcrtc）
   与 JIT 适配；
3. 设备架构经 `hpccinfo` 自动探测，设备属性经运行时 API 查询；
4. 源码构建 wheel（`USE_HPCC=1`，TVM 随树构建），支撑 tileops-mars 算子套件
   （二元算术/归约）真卡通过；
5. 运行期依赖配对 `apache-tvm-ffi`（ABI 配对版本见 AGENTS.md）。

**不支持 / 已知限制**：
1. `USE_HPCC` 构建不含 cuda/rocm 后端能力（相关探测函数按 hpcc 语义返回）；
2. float32 `T.gemm` 走 Tensor Core TF32 路径（hpcc 仅注册 MMA gemm 实现，无
   SIMT f32 回退），精度为 TF32 级；
3. 量化 kernel 未专项验证/未基准（如实标注）；
4. `nvrtc`/`cutedsl` 执行后端不适用（hpcc 栈运行时编译后端为 hcrtc）；
5. SDK 随附预编译 wheel 出自更晚的内部状态（backend 注册已重构），与本树存在
   差异——对照行为以本树源码为准，勿从预编译 wheel 回填。

## 3. 功能

**功能能力**：
1. TileLang DSL 编写 kernel → hpcc 后端编译 → Mars GPU 执行（GEMM/elementwise/
   归约/cast 等 tile 级算子模式）；
2. 软件流水线（`T.Pipelined`）、shared/fragment 存储层次、Tensor Core MMA
   （f16/bf16/f32-TF32）；
3. 双执行后端：tvm_ffi（默认）与 hcrtc（运行时编译）；
4. 下游算子库形态：支撑 tileops-mars 等 spec 驱动算子库的运行栈。

**测试覆盖情况**（清单见 [mars/reports/](mars/reports/)，测试代码
[mars/tests/](mars/tests/)）：

| 覆盖类别 | 结论 |
|---|---|
| 算子/编译链 | 端到端 kernel/编译链矩阵 **7/7 通过（100%）**；tileops-mars 算子套件 **271 passed** / 1 xfailed / 1 xpassed；上游测试套件 hpcc 可跑面本次合计 **384 passed / 1 skipped**（host 侧 96 + layout 270 + gemm kernel 17） |
| 函数 API | **25/28，支持率 89.3%**（不支持 3 项均含原因：nvrtc/cutedsl 后端与 cuda/rocm 语言扩展，属有意裁剪） |

## 4. 提示词

```text
在 Mars HTHPCC 真机上构建并验证 tilelang-mars：
1. 检测 HPCC SDK（hpccinfo/htcc/libhcruntime/libmpi.so.40）与 GPU 空闲；
2. 克隆本仓并初始化 3rdparty/tvm 子模块；
3. USE_HPCC=1 python3 -m build -w --no-isolation -Cwheel.py-api=cp39 构建 wheel（构建树无 .git）；
4. 安装 wheel 与运行依赖（HPCC_PATH 先于 import torch 生效，LD_LIBRARY_PATH 含 ompi/lib）；
5. bash mars/tests/run_all.sh 一键功能测试（GPU 锁排队），核对覆盖率结论。
```

完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

前置条件：HPCC SDK（`htcc` + 运行时 + MPI 库）+ CMake/Ninja/C++ 编译器 +
构建期 Python 依赖预装；仅需 `3rdparty/tvm` 子模块。

```bash
git submodule update --init --recursive --depth 1 3rdparty/tvm
USE_HPCC=1 python3 -m build -w --no-isolation -Cwheel.py-api=cp39
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 6. 验证

```bash
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
python -c "import tilelang; import tilelang.hpcc; print(tilelang.__version__)"
bash mars/tests/run_all.sh   # 一键功能测试（共享机配合 GPU 锁排队）
```

测试条件：Mars GPU 真卡；import 须带 MPI 库路径。逐项实测数据与测试覆盖明细
见 [AGENTS.md](AGENTS.md) §6。

## 7. 运行（Demo）

1. 使用形态：以 TileLang DSL 编写 kernel，经 hpcc 后端编译运行；最小 kernel
   （elementwise/gemm）示例与运行方式见 [AGENTS.md](AGENTS.md)「验证」节与
   [mars/PROMPT.md](mars/PROMPT.md)。
2. 算子套件：本仓 wheel 支撑 tileops-mars 二元算术/归约算子套件（运行方式见
   tileops-mars）。
3. 算子性能：未开展专项基准（量化 kernel 未基准，如实标注）。

## 8. Requirements

- **硬件**：Mars GPU（真卡验证用）。
- **软件门槛**：HTHPCC SDK ≥ 3.10.2（`htcc`/`hpccinfo`/`libhcruntime.so`/`ompi/lib`）。
- **关键依赖**（精确版本锁定见 [mars/requirements.txt](mars/requirements.txt)，
  安装脚本 [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)，离线感知）：

| 依赖 | 版本 |
|---|---|
| torch（Mars 栈配对构建） | 2.13.0 |
| apache-tvm-ffi（ABI 配对，精确标识见 AGENTS.md） | 0.1.11 |
| z3-solver | 4.15.4.0（`>=4.13,<4.15.5`） |

## 9. Release 情况

各版本以 tag 发布（源码发布，不附预编译 wheel 附件）；见
[Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作
（引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
