# Installation Guide

## Installing with pip

_TO BE IMPLEMENTED_

## Building from Source

### Prerequisites

- **Operating System**: Linux
- **Python Version**: >= 3.10
- **HPCC Version**: >= 3.3.0

**OS-level prerequisites**

On Ubuntu/Debian-based systems using the following commands:

```bash
apt-get update
apt-get install -y python3 python3-dev python3-setuptools gcc zlib1g-dev build-essential cmake libedit-dev git
```

**HPCC SDK**

This section describes installing HPCC SDK on a native Linux environment. Or please skip to the [HPCC-Pytorch image](#hpcc-pytorch-image) section and use hpcc-pytorch docker image instead.

Check out [repos.mars](https://repos.mars-tech.com/gitea/repos/index/wiki/HPCC.md) and install driver/sdk/cu-bridge/pytorch

Install mars-driver and hpcc-sdk

``` bash
curl -fsSL https://repos.mars-tech.com/public.gpg.key | apt-key add -
echo "deb [arch=$(dpkg --print-architecture)] https://repos.mars-tech.com/r/hpcc-sdk-deb/ stable main" | tee /etc/apt/sources.list.d/hpcc-sdk-deb.list
echo "deb [arch=$(dpkg --print-architecture)] https://repos.mars-tech.com/r/mars-driver-ubuntu/ stable main" | tee /etc/apt/sources.list.d/mars-driver-ubuntu.list

apt-get update

apt-get install hpcc-sdk mars-driver

usermod -aG video ${USER}

reboot
```

Install cu-bridge

``` bash
export HPCC_PATH=/opt/hpcc
git clone https://gitee.com/mars-hpcc/cu-bridge.git
sudo chmod 755 cu-bridge -Rf
cd cu-bridge
mkdir build && cd ./build
cmake -DCMAKE_INSTALL_PREFIX=/opt/hpcc/tools/cu-bridge ../
make && make install
```

Install pytorch

``` bash
pip install apex dropout_layer_norm flash_attn fused_dense_lib rotary_emb torch torchaudio torchvision triton xentropy_cuda_lib xformers -i https://repos.mars-tech.com/r/hpcc-pypi/simple --trusted-host repos.mars-tech.com
```

<a id="hpcc-pytorch-image"></a>

**HPCC-Pytorch image**

Check out [Installing Docker Engine](https://docs.docker.com/engine/install/ubuntu/) and install docker prerequisites

Check out [mars docker](https://sw-download.mars-tech.com/docker) and download pytorch image.

``` bash
docker login cr.mars-tech.com   # use your own registry credentials (not embedded in this doc)
docker pull cr.mars-tech.com/public-library/hpcc-pytorch:3.3.0.4-torch2.6-py310-ubuntu24.04-amd64

docker run -it --net=host --device=/dev/dri --device=/dev/htcd --group-add video --name tilelang-mars cr.mars-tech.com/public-library/hpcc-pytorch:3.3.0.4-torch2.6-py310-ubuntu24.04-amd64 /bin/bash

apt-get update
apt-get install -y cmake git
```

> **Note**: mars driver should be installed already.

**Python packages prerequisites**

``` bash
pip install z3-solver cython psutil cloudpickle tqdm torch-c-dlpack-ext
```

> **Note**: Version of z3-solver should be >= 4.13.0, include and lib directories should be found at installation path.

### Build

Clone the tilelang repository

``` bash
git clone --recursive https://github.com/tile-ai/tilelang-mars.git
```

Build with HPCC enabled, git committer must be identified.

``` bash
git config --global user.email "you@example.com"
git config --global user.name "Your Name"

cd tilelang-mars
USE_HPCC=ON cmake -B build
make -C build -j 32
```

Install tvm-ffi

``` bash
cd 3rdparty/tvm/3rdparty/tvm-ffi && pip install . && cd -
```

### Verify

``` bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=${HPCC_PATH}/lib:${HPCC_PATH}/htgpu_llvm/lib:$LD_LIBRARY_PATH
export PATH=${HPCC_PATH}/htgpu_llvm/bin:${PATH}
export PYTHONPATH=/path/to/tilelang-mars:$PYTHONPATH

python -c "import tilelang; print(tilelang.__version__)"

python path/to/tilelang-mars/examples/quickstart.py
```
