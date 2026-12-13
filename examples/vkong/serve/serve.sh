#!/usr/bin/env bash
# The server on the port vkong publishes, with /metrics for Prometheus.
set -euo pipefail
W=/work
exec $W/vwedjat/build/cuda-release/bin/vwedjat serve \
    --model $W/models/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf \
    --device CUDA0 --host 0.0.0.0 --port "${PORT:-8080}" --enable-metrics
