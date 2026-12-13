# vwedjat on a rented GPU with VKong

Two recipes that build vwedjat from GitHub on an RTX 4090 and run Nemotron 3.5 ASR
(NVIDIA's `q8_0` GGUF). Both are runnable as they are.

| Folder | VKong App | What it does |
|---|---|---|
| [bench](bench) | task `vwedjat-bench` | builds `cpu-release` and `cuda-release`, runs `ctest` with the real checkpoint (including a transcription of `jfk.wav` that must match the expected text), then `vwedjat bench` on CPU and GPU: one stream, 4 and 16 streams, and 1 and 8 streams fed at real time |
| [serve](serve) | service `vwedjat-serve` | builds `cuda-release` and runs `vwedjat serve --enable-metrics` on port 8080 at a public URL |

## Prerequisites

- The VKong CLI, signed in: see https://vkong.tli-tech.com/download, then `vkong login`.
- Credit in the workspace. `vkong.yaml` caps the price at $0.60 / hour; the 4090s
  found while writing this cost $0.28-0.44 / hour.

Each recipe clones `https://github.com/dotieuthien/vwedjat` at `REF` (top of `setup.sh`,
default `main`). The project folder itself is only the recipe: VKong leaves folders
named `models/` out of the files it sends, so the repository is not synced.

## Benchmark

```sh
cd examples/vkong/bench
vkong validate
vkong run          # shows the machine and its price, asks, then streams the output
```

Setup (tools, two builds, the 742 MB checkpoint, test audio) takes 10-15 minutes
the first time; `bench.sh` then takes a few minutes. Run it again on the same machine
after a change with `vkong attach <machine> --update` (the `vk_...` id `vkong run`
prints). The main README explains the bench output under "Metrics, tracing and
benchmarks".

## Serve

```sh
cd examples/vkong/serve
vkong deploy       # prints public_url=https://...
```

Then, with that URL:

```sh
curl $URL/health
curl $URL/v1/audio/transcriptions -F file=@speech.wav -F model=nemotron-3.5-asr-streaming   # 16 kHz mono WAV
curl $URL/metrics                                                             # Prometheus
```

To watch it in Grafana, point `examples/monitoring/prometheus.yaml` at the URL's host
(scheme `https`, port 443).

## Stop

A machine bills until it is released:

```sh
vkong app list
vkong app stop vwedjat-bench     # or vwedjat-serve
```

## Settings

`vkong.yaml`: `gpu` (any CUDA GPU works; `CMAKE_CUDA_ARCHITECTURES=native` builds for the
one rented), `max_price`, `region` (`US` keeps GitHub and Hugging Face downloads fast),
`min_download_mbps`, `min_ram_gb` (the CUDA build of ggml compiles many files at once).
