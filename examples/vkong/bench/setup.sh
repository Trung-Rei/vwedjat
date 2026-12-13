#!/usr/bin/env bash
# Once per machine: build tools, vwedjat for CPU and CUDA, the checkpoint, test audio.
set -euo pipefail
REF=main   # the vwedjat branch, tag or commit to build
W=/work
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq build-essential cmake ninja-build git wget ca-certificates python3 >/dev/null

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
# test audio: 11 s of speech from whisper.cpp's samples (MIT), and the same 5 times (55 s)
fetch https://raw.githubusercontent.com/ggml-org/whisper.cpp/v1.7.6/samples/jfk.wav $W/audio/jfk.wav
[ -s $W/audio/jfk5.wav ] || python3 - $W/audio/jfk.wav $W/audio/jfk5.wav <<'PY'
import sys, wave
src = wave.open(sys.argv[1])
frames = src.readframes(src.getnframes())
out = wave.open(sys.argv[2], "wb")
out.setparams(src.getparams())
out.writeframes(frames * 5)
PY
