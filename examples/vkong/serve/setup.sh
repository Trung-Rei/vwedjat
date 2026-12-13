#!/usr/bin/env bash
# Once per machine: build tools, vwedjat for CUDA, the checkpoint.
set -euo pipefail
REF=main   # the vwedjat branch, tag or commit to build
W=/work
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq build-essential cmake ninja-build git wget ca-certificates >/dev/null

[ -d $W/vwedjat/.git ] || git clone -q https://github.com/dotieuthien/vwedjat.git $W/vwedjat
git -C $W/vwedjat fetch -q origin "$REF"
git -C $W/vwedjat checkout -q -f --detach FETCH_HEAD
echo "vwedjat $(git -C $W/vwedjat log -1 --format='%h %s')"

cd $W/vwedjat
cmake --preset cuda-release -DCMAKE_CUDA_ARCHITECTURES=native > $W/configure.log 2>&1 || { tail -30 $W/configure.log; exit 1; }
cmake --build --preset cuda-release -j > $W/build.log 2>&1 || { grep -E "error" $W/build.log | head -30; exit 1; }

M=$W/models/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf
if [ ! -s $M ]; then
    mkdir -p $W/models
    wget -q -O $M.part https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/main/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf
    mv $M.part $M
fi
