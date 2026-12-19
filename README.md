# tilelang-mars

## 概述

**TileLang** 是面向高性能 GPU kernel 的简洁 DSL：Pythonic 语法 + TVM 编译基础设施，用于编写 tile 级并行算子并编译为设备代码。本仓是 TileLang 的 **Mars HTHPCC（hpcc）源码移植版**：提供 `tilelang.hpcc` 后端（TileLang DSL → TVM TIR → HPCC 设备代码，经 `htcc` 编译为可在 Mars GPU 上运行的 kernel），并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[tile-ai/tilelang](https://github.com/tile-ai/tilelang)（MIT）。
> **Mars 版本**：`tilelang0.1.13-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- `tilelang.hpcc` 后端：与 cuda/rocm/metal 同款的 `register_device_codegen` 机制注册，功能自洽；
- 编译链 `htcc`（SDK `htgpu_llvm`）+ `hc_runtime`；运行时编译后端（hcrtc）与 JIT 适配；
- 设备架构经 `hpccinfo` 自动探测，设备属性经运行时 API 查询；
- 源码构建 wheel（`USE_HPCC=1`，TVM 随树构建），支撑 tileops-mars 算子套件（二元算术/归约）真卡通过；
- 运行期依赖配对 `apache-tvm-ffi`（ABI 配对版本见 AGENTS.md）。

**不支持 / 已知限制**：
- `USE_HPCC` 构建不含 cuda/rocm 后端能力（相关探测函数按 hpcc 语义返回）；
- 量化 kernel 未专项验证/未基准（如实标注）；
- SDK 随附预编译 wheel 出自更晚的内部状态（backend 注册已重构），与本树存在差异——对照行为以本树源码为准，勿从预编译 wheel 回填。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.1.13 | 唯一版本线：`tilelang.hpcc` 后端 + 源码构建 wheel |

## 编译

前置条件：HPCC SDK（`htcc` + 运行时 + MPI 库）+ CMake/Ninja/C++ 编译器 + 构建期 Python 依赖预装；仅需 `3rdparty/tvm` 子模块。

```bash
git submodule update --init --recursive --depth 1 3rdparty/tvm
USE_HPCC=1 python3 -m build -w --no-isolation -Cwheel.py-api=cp39
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
python -c "import tilelang; import tilelang.hpcc; print(tilelang.__version__)"
```

测试条件：Mars GPU 真卡；import 须带 MPI 库路径。最小 gemm/matmul kernel 与 torch 参考在精度内一致，并支撑 tileops-mars 算子套件（逐项实测数据见 [AGENTS.md](AGENTS.md)）；上游测试面 `testing/python/`（pytest，hpcc 用例按白名单管理）。

## 运行

- 使用形态：以 TileLang DSL 编写 kernel，经 hpcc 后端编译运行；import 冒烟与最小 kernel（gemm/matmul）编译运行示例见 [AGENTS.md](AGENTS.md)「验证」节。
- 算子套件：本仓 wheel 支撑 tileops-mars 二元算术/归约算子套件（运行方式见 tileops-mars）。
- 算子性能：未开展专项基准（量化 kernel 未基准，如实标注）。

## Release 情况

各版本以 tag 发布（源码发布，不附预编译 wheel）；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作（引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
