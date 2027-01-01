# tilelang-mars

[中文版](README_CN.md)

## 1. Overview

1. **TileLang** is a concise DSL for high-performance GPU kernels: Pythonic
   syntax + the TVM compilation infrastructure, for writing tile-level parallel
   operators (GEMM, FlashAttention, LinearAttention, etc.) and compiling them
   to device code.
2. This repository is the **Mars HTHPCC (hpcc) source port** of TileLang: it
   provides the `tilelang.hpcc` backend (TileLang DSL → TVM TIR → HPCC device
   code, compiled by `htcc` into kernels runnable on Mars GPU), with
   compilation and functional verification completed on real Mars GPU hardware.

> Upstream source: [tile-ai/tilelang](https://github.com/tile-ai/tilelang) (MIT).
> Upstream README backup: [mars/README.orig.md](mars/README.orig.md).

### Versions

| Branch | Upstream version | Status | Highlights |
|---|---|---|---|
| `main` | 0.1.13 | ✅ real-card verified | single version line: `tilelang.hpcc` backend + source-built wheel |

> Version caliber and mars version identifier: see [AGENTS.md](AGENTS.md).

## 2. Features

**Supported**:
1. `tilelang.hpcc` backend: registered via the same `register_device_codegen`
   mechanism as cuda/rocm/metal, functionally self-contained;
2. Compilation chain `htcc` (SDK `htgpu_llvm`) + `hc_runtime`; runtime
   compilation backend (hcrtc) and JIT adaptation;
3. Device architecture auto-detected via `hpccinfo`; device attributes queried
   via the runtime API;
4. Source-built wheel (`USE_HPCC=1`, TVM built in-tree) supporting the
   tileops-mars operator suite (binary arithmetic / reduction) passing on real
   cards;
5. Runtime dependency pairing `apache-tvm-ffi` (ABI-paired version: see
   [AGENTS.md](AGENTS.md)).

**Not supported / known limits**:
1. The `USE_HPCC` build does not include cuda/rocm backend capabilities (the
   related probe functions return hpcc semantics);
2. float32 `T.gemm` takes the Tensor Core TF32 path (hpcc registers only the
   MMA gemm implementation, no SIMT f32 fallback); precision is TF32-level;
3. Quantized kernels not specifically verified / not benchmarked (marked
   as-is);
4. `nvrtc` / `cutedsl` execution backends not applicable (the hpcc-stack
   runtime compilation backend is hcrtc);
5. The SDK-shipped precompiled wheel comes from a later internal state (backend
   registration refactored) and differs from this tree — reference behavior
   takes this tree's source as authoritative; do not backfill from the
   precompiled wheel.

## 3. Functionality

**Core capabilities**:
1. Write kernels in the TileLang DSL → compile via the hpcc backend → execute
   on Mars GPU (GEMM / elementwise / reduction / cast and other tile-level
   operator patterns);
2. Software pipelining (`T.Pipelined`), shared/fragment storage hierarchy,
   Tensor Core MMA (f16/bf16/f32-TF32);
3. Dual execution backends: tvm_ffi (default) and hcrtc (runtime compilation);
4. Downstream operator-library shape: supports the runtime stack of
   spec-driven operator libraries such as tileops-mars.

**Test coverage** (lists in [mars/reports/](mars/reports/), test code in
[mars/tests/](mars/tests/)):

| Category | Result |
|---|---|
| Operators / compilation chain | end-to-end kernel / compilation-chain matrix **7/7 passed (100%)**; tileops-mars operator suite **271 passed** / 1 xfailed / 1 xpassed; upstream test suite hpcc-runnable surface total **384 passed / 1 skipped** (host side 96 + layout 270 + gemm kernel 17) |
| Function API | **25/28, support rate 89.3%** (all 3 unsupported items carry reasons: nvrtc/cutedsl backends and cuda/rocm language extensions — intentional trimming) |

## 4. Prompt

```text
Build and verify tilelang-mars on a Mars HTHPCC real machine:
1. Detect the HPCC SDK (hpccinfo/htcc/libhcruntime/libmpi.so.40) and GPU idleness;
2. Clone this repo and initialize the 3rdparty/tvm submodule;
3. Build the wheel: USE_HPCC=1 python3 -m build -w --no-isolation -Cwheel.py-api=cp39 (build tree without .git);
4. Install the wheel and runtime deps (HPCC_PATH must be set before importing torch; LD_LIBRARY_PATH must include ompi/lib);
5. Run bash mars/tests/run_all.sh as the one-shot functional test (GPU lock queueing) and check the coverage conclusions.
```

Full prompt and constraints: [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

Prerequisites: HPCC SDK (`htcc` + runtime + MPI libs) + CMake/Ninja/C++
compiler + preinstalled build-time Python deps; only the `3rdparty/tvm`
submodule is needed.

```bash
git submodule update --init --recursive --depth 1 3rdparty/tvm
USE_HPCC=1 python3 -m build -w --no-isolation -Cwheel.py-api=cp39
```

Full build environment, dependencies and real-machine notes:
[AGENTS.md](AGENTS.md).

## 6. Verify

```bash
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
python -c "import tilelang; import tilelang.hpcc; print(tilelang.__version__)"
bash mars/tests/run_all.sh   # one-shot functional test (GPU lock queueing on shared hosts)
```

Test conditions: real Mars GPU; the import requires the MPI library path.
Per-item measured data and test coverage details: [AGENTS.md](AGENTS.md) §6.

## 7. Run (Demo)

1. Usage shape: write kernels in the TileLang DSL, compile and run via the hpcc
   backend; minimal kernel (elementwise/gemm) examples and run instructions
   see [AGENTS.md](AGENTS.md) ("Verify" section) and
   [mars/PROMPT.md](mars/PROMPT.md).
2. Operator suite: this repo's wheel supports the tileops-mars binary
   arithmetic / reduction operator suite (see tileops-mars for how to run).
3. Operator performance: no dedicated benchmarks conducted (quantized kernels
   not benchmarked; marked as-is).

## 8. Requirements

- **Hardware**: Mars GPU (for real-card verification).
- **Software floor**: HTHPCC SDK ≥ 3.10.2 (`htcc` / `hpccinfo` /
  `libhcruntime.so` / `ompi/lib`).
- **Key dependencies** (exact version pins in
  [mars/requirements.txt](mars/requirements.txt); installer
  [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh), offline-aware):

| Dependency | Version |
|---|---|
| torch (Mars-stack paired build) | 2.13.0 |
| apache-tvm-ffi (ABI pairing; exact identifier see AGENTS.md) | 0.1.11 |
| z3-solver | 4.15.4.0 (`>=4.13,<4.15.5`) |

## 9. Release

Each version is released by tag (source releases, no precompiled wheel
assets); see the [Releases](../../releases) page.
License and citation: see [LICENSE](LICENSE) (MIT); if this work helps your
research, please cite the original work (citation info in the upstream repo).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
