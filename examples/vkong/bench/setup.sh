#!/usr/bin/env bash
# Once per machine: build tools, vwedjat for CPU and CUDA, the checkpoint, test audio.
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

build() { # preset, cmake options...
    local preset=$1; shift
    (cd $W/vwedjat && cmake --preset $preset "$@" > $W/$preset.configure.log 2>&1) || { tail -30 $W/$preset.configure.log; exit 1; }
    (cd $W/vwedjat && cmake --build --preset $preset -j > $W/$preset.build.log 2>&1) || { grep -E "error" $W/$preset.build.log | head -30; exit 1; }
}
build cpu-release -DGGML_NATIVE=ON
build cuda-release -DCMAKE_CUDA_ARCHITECTURES=native

fetch() { # url, file
    [ -s "$2" ] && return
    mkdir -p "$(dirname "$2")"
    wget -q -O "$2.part" "$1" && mv "$2.part" "$2"
}
fetch https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/main/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf \
      $W/models/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf
# test audio of NeMo-Speech.cpp (Apache-2.0): 11 s of read speech, 60 s of a meeting (AMI corpus)
NS=https://raw.githubusercontent.com/NVIDIA/NeMo-Speech.cpp/abb0523/test_files
fetch $NS/asr/wav/test/jfk.wav $W/audio/jfk.wav
fetch $NS/diar/ami_en2002d_2132.wav $W/audio/ami.wav
