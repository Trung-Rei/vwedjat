#!/usr/bin/env bash
# Tests with the real checkpoint, then vwedjat bench on the CPU and the GPU.
set -uo pipefail
W=/work
M=$W/models/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf
CPU=$W/vwedjat/build/cpu-release/bin/vwedjat
GPU=$W/vwedjat/build/cuda-release/bin/vwedjat

echo "== machine"
echo "vwedjat $(git -C $W/vwedjat log -1 --format='%h %s')"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "CPU: $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) threads"

echo "== ctest (real checkpoint)"
# the transcript NeMo-Speech.cpp (abb0523, --stream, right context 3) gives for jfk.wav
export VWEDJAT_TEST_NEMOTRON=$M VWEDJAT_TEST_NEMOTRON_WAV=$W/audio/jfk.wav
export VWEDJAT_TEST_NEMOTRON_TEXT="And so my fellow Americans ask not what your country can do for you. Ask what you can do for your country"
(cd $W/vwedjat && ctest --preset cpu-release --output-on-failure 2>&1 | tail -4)

run() { echo; echo "== vwedjat bench $*"; "$@" 2>&1; }
for dev in CPU CUDA0; do
    bin=$CPU; [ $dev = CUDA0 ] && bin=$GPU
    run $bin bench -m $M --device $dev $W/audio/jfk.wav
    run $bin bench -m $M --device $dev $W/audio/ami.wav
    run $bin bench -m $M --device $dev --streams 4 --rounds 2 $W/audio/ami.wav
    run $bin bench -m $M --device $dev --streams 16 --rounds 1 $W/audio/ami.wav
    run $bin bench -m $M --device $dev --realtime --rounds 1 $W/audio/ami.wav
    run $bin bench -m $M --device $dev --realtime --streams 8 --rounds 1 $W/audio/ami.wav
done
