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
5. 上游测试面：`testing/python/`（pytest）；hpcc 相关用例按白名单机制管理
   （`tilelang.testing.requires_cuda` 将 hpcc 视为 CUDA-like 目标）。
6. 真卡实测结果：源码构建 wheel（`USE_HPCC=1`，TVM 随树构建）支撑 tileops-mars
   算子套件（`test_binary_arith` + `test_argreduce`）：**271 passed** /
   1 xfailed / 1 xpassed。真卡验证范围为二元算术/归约算子套件——**量化 kernel
   未专项验证/未基准**（如实标注）。

### 测试覆盖明细（功能测试闭环，2026-12-24 批次）

测试代码：`mars/tests/`（一键运行 `bash mars/tests/run_all.sh`；共享机配合 GPU 锁
排队 `flock -w 7200 <lock> ...`；脚本自动 export `HPCC_PATH`——**须先于 import torch**，
mars 版 torch 以 `USE_HPCC = bool(os.getenv("HPCC_PATH"))` 门控）。
覆盖清单：`mars/reports/ops-coverage.md`（算子/编译链）、
`mars/reports/api-coverage.md`（函数 API）。

| 面 | 结果 | 说明 |
|---|---|---|
| `mars/tests/` 功能套件 | **13/13 passed** | import/版本/目标解析/架构探测 + 编译链（tvm_ffi/hcrtc 双后端）+ 5 个代表性 kernel 全链对拍 |
| 上游 host 侧测试面 | **96 passed** | `testing/python/{test_version_provider,arith,utils}` |
| 上游 layout 测试面 | **270 passed / 1 skipped** | `testing/python/layout`（10 文件） |
| 上游 gemm kernel 测试面 | **17/17 passed** | `test_tilelang_kernel_gemm.py`（f16/bf16/f32/i8/f64 × 布局，真卡） |
| tileops-mars 下游套件（复跑） | **271 passed** / 1 xfailed / 1 xpassed | 与既有实测一致（回归门禁） |

环境核实（与本仓 HEAD 对应）：真机运行栈内 `tilelang/hpcc/codegen.py`、
`tilelang/contrib/htcc.py`、`tilelang/carver/arch/driver/hpcc_driver.py` 与本树逐文件
md5 一致；VERSION 口径 `0.1.13+mars3.10.2.6`；`libmpi.so.40` 位于 `$HPCC_PATH/ompi/lib`；
`tilelang/backend/` 无 `module.py`（未从预编译 wheel 回填，红线合规）。

### 已知问题与规避（本批次新增）

1. **hcrtc 执行后端在已安装 wheel 下模板头缺失**：现象——`execution_backend="hcrtc"`
   编译报 `tl_templates/hpcc/reduce.h file not found`；根因——wheel 将 `src/` 映射到
   `tilelang/src/`（pyproject scikit-build 映射），而 `hcrtc.py` 原按源码检出布局取
   `parents[2]/src`（= site-packages/src，不存在）；规避/修复——本批已改
   `tilelang/contrib/hcrtc.py` 为「包内 `tilelang/src` 优先、回落仓库根 `src`」双布局
   解析（`fix:` 提交），修复后 hcrtc 全链通过。源码检出布局行为不变。
2. **float32 `T.gemm` 精度为 TF32 级**：现象——f32 GEMM（K=256）vs CPU fp64 参考最大
   绝对偏差 ~0.057；根因——hpcc 后端仅注册 `"hpcc.mma"` 一种 gemm 实现，f32 一律走
   Tensor Core TF32 路径（无 SIMT f32 回退，上游未实现）；处置——测试以 fp64 参考 +
   TF32 级容差对拍（`mars/tests/test_03_kernels.py`），已知限制如实入清单
   （`mars/reports/ops-coverage.md` 不支持项 5）。torch 侧 oracle 注意关闭
   `allow_tf32` 防 TF32 伪差。
3. **HPCC 后端 PDL kernel 的 host launcher 曾生成 CUDA launch API（已修复）**：现象——使用 `T.pdl_sync`/`T.pdl_trigger` 的 kernel 经 source wrapper 编译报 htcc 失败（生成码含 `cudaLaunchKernelEx` + `cudaLaunchAttributeProgrammaticStreamSerialization`，htcc 工具链无此 CUDA PDL launch API）；根因——`TLHPCCSourceWrapper.create_dispatch_func` 的 `pdl_sync_map` 分支复用 CUDA `KERNEL_LAUNCH_FUNC_CODE` 模板；规避/修复——已改为 HPCC 原生 `<<<>>>` launch（PDL 在 launch 时退化为 no-op，设备侧 grid-dependency sync 已由 codegen 处理，正确性不变）；验证——依赖方推理 kernel 集 53/53 jit entry 真卡编译通过 + mars/tests 13/13 回归。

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
- float32 `T.gemm` 走 Tensor Core TF32 路径（hpcc 仅注册 `"hpcc.mma"` gemm 实现，无 SIMT
  f32 回退）；精度为 TF32 级，高精度 f32 GEMM 需求方须知晓（见「已知问题与规避」2）。
- z3（`USE_PYPI_Z3`）用于 TileLang 优化期；构建环境需能取到 z3-solver wheel。