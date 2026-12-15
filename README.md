<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" width="128" alt="vwedjat logo: the wedjat eye over a V">
  </picture>
</p>

# vwedjat

Speech models on [ggml](https://github.com/ggml-org/ggml), in C++17, behind an
OpenAI-compatible server. Streaming speech recognition on CPU, NVIDIA GPUs and Apple GPUs,
many streams at once, with Prometheus metrics built in.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

```sh
vwedjat serve --model nvidia/nemotron-3.5-asr-streaming-0.6b --format gguf --port 8080
curl localhost:8080/v1/audio/transcriptions -F file=@speech.wav
```

Or open http://localhost:8080 to upload audio, or record and see the text as you speak.

## Models

| Model | Task | Checkpoint |
|---|---|---|
| [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | speech recognition, streaming, multilingual | `--format gguf` (Q8_0, 742 MB) or `--format safetensors` (F32, 2.5 GB) |
| [Streaming Zipformer (icefall, LibriSpeech)](https://huggingface.co/dotieuthien/zipformer-streaming-en) | speech recognition, streaming, English | `--model dotieuthien/zipformer-streaming-en` (safetensors F32, 262 MB) |
| [Zipformer (icefall, LibriSpeech)](https://huggingface.co/dotieuthien/zipformer-en) | speech recognition, whole utterance, English | `--model dotieuthien/zipformer-en` (safetensors F32, 260 MB) |
| CosyVoice3 | text to speech | in progress |

Devices: **CPU**, **CUDA** (NVIDIA) and **Metal** (Apple).

## Quick start

```sh
git clone https://github.com/dotieuthien/vwedjat && cd vwedjat
cmake --preset cpu-release && cmake --build --preset cpu-release   # or cuda-release, metal-release

build/cpu-release/bin/vwedjat transcribe --model nvidia/nemotron-3.5-asr-streaming-0.6b --format gguf speech.wav
```

`speech.wav` is a 16 kHz WAV file (16-bit PCM or float; stereo is mixed down).

## Build

Requires CMake 3.21+, a C++17 compiler and, for NVIDIA GPUs, the CUDA toolkit. ggml and
the other dependencies are fetched on the first configure.

| Preset | Device |
|---|---|
| `cpu-release` | CPU (Accelerate on macOS) |
| `cuda-release` | NVIDIA GPU; add `-DCMAKE_CUDA_ARCHITECTURES=89` (your GPU) or `=native` |
| `metal-release` | Apple GPU |
| `cpu-debug` | CPU, for development |

```sh
cmake --preset cuda-release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build --preset cuda-release
ctest --preset cuda-release
```

Binaries go to `build/<preset>/bin/`.

- Configure hangs at `Performing Test GGML_MACHINE_SUPPORTS_...`: add `-DGGML_NATIVE=OFF`.
- Offline or behind a proxy: clone ggml once and pass `-DVWEDJAT_GGML_SOURCE_DIR=<path>`.

## Usage

```sh
vwedjat devices                              # CPU, CUDA0, Metal, ...
vwedjat transcribe --model M [--device D] speech.wav
vwedjat serve --model M [--device D] [--host 0.0.0.0] [--port 8080] [--enable-metrics] [--no-webui]
              [--max-audio-clip-s 30] [--max-total-audio-s 3600] [--max-concurrent-chunks 8]
vwedjat bench --model M [--device D] [--streams N] [--realtime] speech.wav
vwedjat inspect --model M                    # hparams and pipeline, without loading weights
```

`M` is a local `.gguf` file, a model folder (`config.json` + `*.safetensors`), or a Hugging
Face repo, downloaded once to `~/.cache/vwedjat` (`HF_TOKEN` for private repos). When a repo
has more than one choice, pick it; the error lists what the repo has:

```sh
--model nvidia/nemotron-3.5-asr-streaming-0.6b --format gguf    # repo has GGUF and safetensors
--model user/model-GGUF --quant Q4_K_M                           # repo has several GGUF files
--model dotieuthien/zipformer-streaming-en                       # one choice: nothing to add
```

`--device` defaults to the first GPU, else the CPU. `--model` can be repeated in `serve` to
serve several models; `--format`, `--quant` and `--served-model-name` apply to the
`--model` before them.

### Server

| Endpoint | |
|---|---|
| `GET /` | Web UI: upload audio (any format the browser decodes), or record and watch the text appear as you speak; text to speech when a TTS model is served. `--no-webui` turns it off |
| `POST /v1/audio/transcriptions` | multipart `file` (WAV at the model's rate), `model`, `response_format` (`json`, `text`), `stream` (SSE `transcript.text.delta` events). With offline models, audio longer than `--max-audio-clip-s` is split at quiet points into chunks transcribed in parallel (`--max-concurrent-chunks`), and audio longer than `--max-total-audio-s` is refused |
| `GET /v1/realtime` (WebSocket) | Live transcription, OpenAI Realtime events: send `input_audio_buffer.append` (base64 PCM16, or binary frames of raw PCM16) at the model's rate, then `input_audio_buffer.commit`; receive `conversation.item.input_audio_transcription.delta` as you speak and `.completed` |
| `POST /v1/audio/speech` | JSON `input`, `model`, `voice`, `response_format` (`wav`, `pcm`), `stream` |
| `GET /v1/models`, `GET /model_info`, `GET /health` | |
| `GET /metrics` | Prometheus, with `--enable-metrics` |
| `GET /docs`, `GET /openapi.json` | Swagger UI to try the API from a browser, and its OpenAPI description |

```sh
curl localhost:8080/v1/audio/transcriptions -F file=@speech.wav -F stream=true
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="none")
print(client.audio.transcriptions.create(model="nemotron-3.5-asr-streaming", file=open("speech.wav", "rb")).text)
```

### Benchmark

```sh
vwedjat bench --model models/nemotron.gguf --device CUDA0 speech.wav                        # real-time factor
vwedjat bench --model models/nemotron.gguf --device CUDA0 --streams 8 --realtime speech.wav # latency of 8 live streams
```

`bench` prints the real-time factor, the time to the first and the final text (p50, p95),
and the time of each stage and model step. `--trace out.json` writes a trace for
[Perfetto](https://ui.perfetto.dev).

Accuracy and capacity under load, on a running server (any OpenAI-compatible one), on
public test sets:

```sh
uv venv && uv pip install -r benchmarks/requirements.txt
vwedjat serve --model nvidia/nemotron-3.5-asr-streaming-0.6b --threads 256 --enable-metrics
python -m benchmarks --dataset librispeech-clean --concurrency 1,8,32                    # N requests in flight
python -m benchmarks --dataset librispeech-clean --min-seconds 9.75 --max-seconds 10.25 \
    --mode sustain --concurrency 64,128,256                                             # N users talking
python -m benchmarks --dataset librispeech-clean --mode realtime --concurrency 8,32      # streaming, /v1/realtime
```

Per level: latency p50 / p90 / p95 / p99, RTFx (seconds of audio per second), WER, the share
of texts equal to the sample transcribed alone, and each stage's batch size and busy share
(from `/metrics`). `--mode` is `closed` (N requests in flight), `burst`
(N at the same instant), `sustain` (N users, each utterance sent when it ends; delay
includes queueing) or `realtime` (N live sessions; end of speech to final text). Give
`serve` at least as many `--threads` as requests in flight. Results go to
`bench-results/`; `python -m benchmarks --help` has the options.

### Monitoring

```sh
vwedjat serve --model models/nemotron.gguf --enable-metrics --port 8080
cd examples/monitoring && docker compose up -d     # Grafana at http://localhost:3000
```

The [dashboard](examples/monitoring) shows requests, latency, throughput and each
stage's batches.

 The metrics are listed in [docs/development.md](docs/development.md#metrics).

### Run on a rented GPU

With [VKong](https://vkong.tli-tech.com/docs), one command rents a GPU, builds vwedjat and
runs the benchmark or the server:

```sh
cd examples/vkong/bench && vkong run       # build, test, benchmark on an RTX 4090
cd examples/vkong/serve && vkong deploy    # the server at a public URL
```

See [examples/vkong](examples/vkong).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.svg">
  <img alt="vwedjat architecture: clients (OpenAI SDK, the web UI, a live microphone) call vwedjat serve; for each model a Coordinator sends requests through its stages, one thread each; in a stage the Scheduler keeps the requests, the BatchPolicy picks each batch and the ModelRunner runs it as ggml graphs on CPU, CUDA or Metal; results stream back the same way. Nemotron ASR has one stage, CosyVoice3 TTS three." src="docs/images/overview-light.svg">
</picture>

The roles follow [sglang-omni](https://github.com/sgl-project/sglang-omni):

- **`vwedjat serve`** takes the HTTP, SSE and WebSocket requests and picks the model by name.
- **Coordinator**, one per model: request ids and state, input to the first stage, output
  back to the server, aborts. It does not batch.
- **Stages**, one thread each: the **Scheduler** keeps the requests (slots, input,
  phases), the **BatchPolicy** picks which run together (a default per stage, or the
  model's own), and the **ModelRunner** runs them as ggml graphs.

Speech recognition is one stage: the session policy takes one chunk of audio per stream
per step, so many live streams share the encoder, and text comes back chunk by chunk.
Text to speech is three stages, and audio comes back as soon as the vocoder makes it.

## Contributing

[docs/development.md](docs/development.md) explains the runtime, the code layout and how
to add a model. Run `ctest` before sending a change; [AGENTS.md](AGENTS.md) has the
checklist.

## License

[MIT](LICENSE). Files ported from other projects keep their original license, named in
their header ([Apache-2.0](licenses/Apache-2.0.txt) or MIT).
