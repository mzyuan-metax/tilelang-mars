# tilelang-mars 构建与验证指南（HPCC 栈）

本仓库是 [TileLang](https://github.com/tile-ai/tilelang) **0.1.13** 面向 Mars HTHPCC（hpcc）
软件栈的适配版本，提供 `tilelang.hpcc` 后端：TileLang DSL → TVM TIR → HPCC 设备代码，
经 HPCC SDK 工具链（`htcc`）编译为可在 Mars GPU 上运行的 kernel。
编译链口径：`htcc`（SDK `htgpu_llvm`）+ `hc_runtime`（`libhcruntime.so`）。
本文档描述构建、测试过程与已知边界。

> **Mars 版本**：`tilelang0.1.13-hpcc3.10.2.6`。

## 版本

- 分发版本号写在 `VERSION` 文件：**`0.1.13+mars3.10.2.6`**（对应 HPCC SDK 3.10.2.x）。
- 版本由 `version_provider.py`（scikit-build `metadata.version.provider`）派生：
  **构建树无 `.git` 时不追加任何后缀**，wheel 版本即 `VERSION` 原文。
  若在 git 检出内构建且未设 `NO_VERSION_LABEL=1`，会追加 backend/git 标签——离线构建
  一律用无 `.git` 的源码导出（rsync/解包），天然得到干净版本。
- 源码谱系：由上游 TileLang 0.1.13 的厂商适配分支做边界感知转换而来（命名全部对齐目标栈
  口径；转换规则明细属运维知识、只留本地迁移技能，不随仓库分发）。参照物说明：SDK 随附的预编译 wheel（`tilelang-0.1.13+hpcc`）
  出自**更晚的内部状态**——其 `tilelang/hpcc/backend.py` + `tilelang/backend/module.py`
  属新的 backend 注册重构；本仓库（公开 0.1.13 谱系）用 `tilelang/hpcc/codegen.py` 的
  `register_device_codegen("hpcc", ...)` 机制（与 cuda/rocm/metal 后端同款），功能自洽，
  **不要**从预编译 wheel 回填 `backend.py`（其依赖的 `tilelang.backend.module` 在本树不存在）。

## 环境要求

- Linux x86_64；Python ≥ 3.10（实测 3.12）
- CMake ≥ 3.26.1、Ninja、C/C++ 编译器（gcc ≥ 11）
- **HPCC SDK**（路径经 `HPCC_PATH`，默认 `/opt/hpcc`）：
  - `bin/hpccinfo`（设备探测，输出 `Name: HTCORE1000/1500/1600` 字段）
  - `htgpu_llvm/bin/htcc`（设备编译）
  - `lib/libhcruntime.so`（运行时）
  - `ompi/lib`（**tilelang import 依赖 `libmpi.so.40`**：`LD_LIBRARY_PATH` 须含 `$HPCC_PATH/ompi/lib`）
- 构建期 Python 依赖（wheel 打包，`--no-isolation` 离线构建需预装）：
  `scikit-build-core`、`cmake`、`ninja`、`wheel`、`packaging`
- 运行期依赖：`torch`、`apache-tvm-ffi`（与 tilelang ABI 配对，元数据要求
  `>=0.1.11,<0.1.13`）、`cloudpickle`、`ml-dtypes`、`numpy`、`psutil`、`tqdm`、
  `typing-extensions`、`z3-solver`（`>=4.13,<4.15.5`）、`torch-c-dlpack-ext`

## 子模块（源码构建）

`.gitmodules` 三个上游：`3rdparty/tvm` → TileLang/tvm、`3rdparty/cutlass` → NVIDIA/cutlass、
`3rdparty/composable_kernel` → ROCm/composable_kernel。

- **`USE_HPCC=1` 构建只需要 `3rdparty/tvm`**（含其嵌套子模块如 tvm-ffi；`src/hpcc/`
  自包含，不依赖 cutlass/CK）。cutlass/CK 仅 cuda/rocm 后端构建需要。
- tvm 需固定在谱系 pin 的 commit（见源仓库 gitlink）。
- 离线机做法：在有网机器 `git fetch --depth 1 origin <tvm-sha>` + checkout +
  `git submodule update --init --recursive --depth 1`，整体 rsync 到构建机
  `3rdparty/tvm/`。

## 构建（wheel）

```bash
# 构建树 = 无 .git 的源码导出；构建依赖已预装进当前 venv
USE_HPCC=1 python3 -m build -w --no-isolation -Cwheel.py-api=cp39
# 产物：dist/tilelang-0.1.13+mars3.10.2.6-cp39-abi3-linux_x86_64.whl
```

要点：
- `USE_HPCC=1` 环境变量选 backend（CMakeLists 按 `ENV{USE_HPCC}` 置位；未选任何
  backend 时才回落 cuda 默认）。**勿**同时设 `USE_CUDA`/`USE_ROCM`。
- `--no-isolation`：离线机构建依赖须预装（见上）；有网环境可去掉走隔离构建。
- `-Cwheel.py-api=cp39`：pyproject 默认 cp38，与生态 wheel 口径（cp39-abi3）对齐需覆盖。
- 开发态可绕过 scikit-build 直接 `USE_HPCC=1 cmake -B build -G Ninja && ninja -C build`
  （产物 .so 在 build/；wheel 打包仍需上面的路径）。
- TVM 随树构建（`add_subdirectory(3rdparty/tvm)`），首次全量构建较重（数十分钟级，
  `-j$(nproc)`）；增量构建快。

## 验证（真卡）

1. `ht-smi` 确认 GPU 空闲。
2. 新 venv 装运行栈：torch（mars 版）、`apache-tvm-ffi` + `tilelang` wheel、其余运行期依赖。
3. import 冒烟（须带 MPI 库路径）：
   ```bash
   export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
   python -c "import tilelang; import tilelang.hpcc; print(tilelang.__version__)"
   ```
4. 最小 kernel 冒烟：`tvm.target.Target({"kind": "hpcc", "mcpu": "htcore1000"})` 编译一个
   gemm/matmul kernel 并运行，结果对 torch 参考（精度内）。
   设备架构探测链路：`tilelang/contrib/htcc.py` 调 `$HPCC_PATH/bin/hpccinfo`，
   正则取 `Name:\s+(HTCORE\d+)`；探测失败回落默认 `htcore1000`。
5. 上游测试面：`testing/python/`（pytest）；hpcc 相关用例按白名单机制管理。
6. 真卡实测结果：源码构建 wheel（`USE_HPCC=1`，TVM 随树构建）支撑 tileops-mars
   算子套件（`test_binary_arith` + `test_argreduce`）：**271 passed** /
   1 xfailed / 1 xpassed。真卡验证范围为二元算术/归约算子套件——**量化 kernel
   未专项验证/未基准**（如实标注）。

## 关键口径（迁移已固化，改动前必读）

- **triple 固定 `htc-mars-hpcchca`**（`src/hpcc/runtime/hpcc_target_kind.cc`），
  与 SDK 工具链一致；mcpu 形如 `htcore1000/1500/1600`。
- 编译器封装：`tilelang/contrib/htcc.py`（`$HPCC_PATH/bin/htcc`）；
  运行时编译后端：`tilelang/contrib/hcrtc.py` + `tilelang/jit/adapter/hcrtc/`。
- 设备属性经 `libhcruntime.so` 的 `hcDeviceGetAttribute`（`tilelang/carver/arch/driver/hpcc_driver.py`）。
- **保留不译名**：`MXFP8`/`MXF8F6F4`（OCP MX 标准数据格式名，非厂商标识）；
  `3rdparty/hip-headers`、`src/cuda/stubs/vendor/cuda.h` 中 `gpuDirectRDMACapable`
  （CUDA/HIP API 字段）；`images/*.svg` 路径数据中的随机子串（非可读文本）。
- 厂商专属 docker 配方已不在树内（构建配方以本文档为准）。

## 已知边界

- 预编译 `+hpcc` wheel 与本源码头存在上述 backend 注册重构差异；对照行为以本树源码为准。
- `USE_HPCC` 构建不含 cuda/rocm 后端能力（`have_tma`/`have_pdl` 等探测函数按 hpcc 语义返回）。
- z3（`USE_PYPI_Z3`）用于 TileLang 优化期；构建环境需能取到 z3-solver wheel。