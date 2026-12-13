# Development

For contributors: how the runtime works, where the code lives, how to add a model or a
scheduler, and the conventions. Coding agents: see also [AGENTS.md](../AGENTS.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/architecture-dark.svg">
  <img alt="Each model is a pipeline: its Coordinator sends a request through one thread per stage (inbox, scheduler, model runner) and the outputs stream back. Nemotron ASR has one stage; CosyVoice3 TTS has three." src="images/architecture-light.svg">
</picture>

## How it works

The runtime follows sglang-omni's roles. sglang-omni runs stages in separate processes
connected by ZMQ. vwedjat runs them in one process, one thread per stage, and a stage
hands its output straight to the next stage's inbox (sglang-omni's same-process path).

```
HTTP threads (serve/openai_api)
   │  Client::submit / open_session / append_session / recv
   ▼
Coordinator ── NewRequest ──► Stage[preprocessing] ──► Stage[tts_engine] ──► Stage[vocoder] ──┐
   ▲                          inbox + thread           inbox + thread        inbox + thread    │
   └──────────────────────────── StreamMessage / CompleteMessage ◄─────────────────────────────┘
```

| vwedjat | sglang-omni | Role |
|---|---|---|
| `PipelineRunner` (`pipeline/runner.cpp`) | `MultiProcessPipelineRunner` | Builds the stages from `PipelineConfig`, starts and stops their threads |
| `Coordinator` (`pipeline/coordinator.cpp`) | `Coordinator` | Request ids and state (pending → running → completed / failed / aborted); sends input to the entry stage; collects `StreamMessage` / `CompleteMessage`; broadcasts aborts |
| `Stage` (`pipeline/stage.cpp`) | `Stage` | Inbox + scheduler + `ModelRunner` + event-loop thread; routes output to the next stage or the Coordinator |
| `Scheduler` (`scheduling/`) | `SimpleScheduler`, `OmniScheduler`, ... | Picks which requests run together; owns slots and phases |
| `ModelRunner` | `ModelRunner` | Model code of one stage: `run_batch(batch, inputs)` |
| `Client` (`pipeline/client.cpp`) | `Client` | What the server (or an app) calls: `submit`, `open_session` / `append_session` / `close_session`, `recv`, `abort` |
| `serve/openai_api`, `serve/protocol`, `serve/launcher` | same | HTTP routes, request schemas, server lifecycle |

Each stage thread runs this loop:

```
while (running) {
    messages = inbox.get_all(block = idle)     // sleeps only when there is nothing to do
    process_input_requests(messages)           // new requests, input chunks, aborts
    if (scheduler.next_batch(batch)) {
        outputs = model_runner.run_batch(batch, inputs)
        route(outputs)                         // next stage's inbox, or the Coordinator
        scheduler.commit(batch)
    }
}
```

The loop never waits on IO. Other threads only put messages into its inbox, and
routing is a direct put. When there is no work, the thread sleeps on a condition
variable and wakes within microseconds of a new message, so an idle server uses no CPU.

Terms:
- **Request:** one client request. It flows through every stage. Each stage's output is
  a `StagePayload` (PCM, tokens or text), which becomes the next stage's input.
- **Slot:** a request owns a slot in each stage, which is the index of its state
  (KV cache, conv cache, LSTM state) in the model runner. A runner resets the slot when
  it sees `item.pos == 0`.
- **Units:** what schedulers count. These are PCM samples, tokens or text bytes,
  depending on the stage.
- **Errors:** if a model runner throws, only the requests in that batch fail. The
  Coordinator aborts them in every stage, and the other requests keep running.

### Schedulers

| Scheduler | Used for | What it picks |
|---|---|---|
| `SimpleScheduler` | Preprocessing, one-shot encoders | Whole closed requests, in arrival order |
| `SessionScheduler` | Streaming ASR (cache-aware encoder) | One fixed chunk per session per step, round-robin; only same-length chunks share a batch |
| `OmniScheduler` | Autoregressive LLMs | One decode token per request first, then chunked prefill with the remaining budget |
| `StreamingVocoderScheduler` | Tokens → audio | A small first chunk for low latency, bigger chunks after, round-robin |

### Models

| Model | Pipeline | Network files |
|---|---|---|
| Nemotron 3.5 ASR Streaming 0.6B (`nemotron-3.5-asr-streaming`) | `asr` [session] | `encoder.cpp`, `decoder.cpp` |
| Fun-CosyVoice3 0.5B (`cosyvoice-3-tts-streaming`) | `preprocessing` [simple] → `tts_engine` [omni] → `vocoder` [streaming_vocoder] | `frontend.cpp`, `llm.cpp`, `flow.cpp`, `hift.cpp` |

The stage names are the same as in sglang-omni's `nemotron3_5_asr` and `fun_cosyvoice3`.

Checkpoints:
- **Nemotron, GGUF:** NVIDIA publishes `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf` in
  [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b).
  Other GGUFs of this model on Hugging Face use other schemas and do not load.
- **Nemotron, safetensors:** the same repo's `model.safetensors` (F32) with transformers'
  `config.json`, `processor_config.json` and `tokenizer.json`. Its tensors are renamed to the
  GGUF names (`hf_tensor_names()`); every weight matches the GGUF's within Q8_0 rounding, and
  the transcripts match (`tests/test_nemotron.cpp`).
- Neither Nemotron checkpoint needs to store the positional encoding or the mel filterbank:
  the model computes both, as transformers does. NVIDIA's GGUF stores them; they are ignored.
- **CosyVoice3:** has no upstream export. The keys in `cosyvoice_3_tts_streaming.cpp` define what our converter must write.

## Layout

```
include/vwedjat/            public API
  proto.hpp                   StagePayload, OmniRequest, RequestState, StreamItem
  config.hpp                  PipelineConfig, StageConfig
  scheduler.hpp               Scheduler, Request, ScheduleBatch, SchedulerKind, SchedulerParams
  model_runner.hpp            ModelRunner, ModelRunnerOutput
  model.hpp                   Model, load_model(), devices
  pipeline.hpp                PipelineRunner
  client.hpp                  Client
  serve.hpp                   ServerArgs, launch_server()
  metrics.hpp                 Prometheus counters / gauges / histograms, Span, Chrome trace
src/
  core/                       ModelLoader: hparams + weights from GGUF / safetensors, ggml devices, metrics
  layers/                     blocks shared by models: mel filterbank
  scheduling/                 one file per scheduler
  pipeline/                   PipelineRunner, Coordinator, Stage, Client, StagePayload, messages
  serve/                      launcher, openai_api, protocol, audio (WAV), model_source (Hugging Face
                              downloads), webui/index.html (the page at GET /, embedded by
                              cmake/embed.cmake)   (library vwedjat_serve)
  models/
    registry.cpp              list of supported models
    <name>/
      <name>.cpp              hparams, pipeline_config(), one ModelRunner per stage, load_<name>()
      <name>.hpp              Params + network classes, shared inside the folder
      <network>.cpp           one file per network
tools/cli/                    the vwedjat command: serve, bench, inspect, devices
tests/                        scheduler, pipeline (threaded), model loading, layers, WAV, metrics, downloads
examples/monitoring/          Prometheus + Grafana with the vwedjat dashboard
examples/vkong/               build, benchmark and serve on a rented GPU
cmake/                        ggml, nlohmann_json, cpp-httplib (+ OpenSSL), embed.cmake
```

The engine (library `vwedjat`) takes and returns mono float PCM. File formats (WAV) and
HTTP live in `serve/` (library `vwedjat_serve`), so an app that embeds the engine
does not pull them in.

Only `include/vwedjat/` is public. Code in `src/` includes it as `<vwedjat/...>`, and
includes internal headers as `"pipeline/..."` or `"models/..."`.

## Metrics

The runtime always records Prometheus metrics (atomic counters, cheap enough to keep on).
Names start with `vwedjat_` and carry a `model` label, plus `stage` (and `span`) where
they apply:

| Metric | Type | |
|---|---|---|
| `vwedjat_num_requests_total`, `vwedjat_num_failed_requests_total`, `vwedjat_num_aborted_requests_total` | counter | Requests |
| `vwedjat_num_active_requests` | gauge | Requests in the pipeline |
| `vwedjat_time_to_first_output_seconds` | histogram | Submit to the first output: text for ASR, audio for TTS |
| `vwedjat_final_latency_seconds` | histogram | End of the input to the last output; for streaming ASR, end of speech to final text |
| `vwedjat_e2e_request_latency_seconds` | histogram | Submit to the last output |
| `vwedjat_audio_input_seconds_total`, `vwedjat_audio_output_seconds_total`, `vwedjat_text_{input,output}_bytes_total` | counter | Work done; their rate is the throughput in x real time |
| `vwedjat_stage_batch_latency_seconds`, `vwedjat_stage_batch_size` | histogram | One `run_batch` of a stage |
| `vwedjat_stage_busy_seconds_total` | counter | Time in `run_batch`; its rate is the stage's busy fraction |
| `vwedjat_stage_running_reqs`, `vwedjat_stage_queue_reqs`, `vwedjat_stage_max_slots` | gauge | Requests holding / waiting for a slot |
| `vwedjat_model_span_seconds` | histogram | A step of the model code (`span` label), timed with `metrics::Span` |
| `vwedjat_engine_load_weights_time` | gauge | Seconds to load the checkpoint |

Model code times its steps with a span; it lands in `vwedjat_model_span_seconds` and in
the trace:

```cpp
#include <vwedjat/metrics.hpp>

void Encoder::forward(...) {
    metrics::Span span("encoder");
    ...
}
```

Benchmarks and the Grafana dashboard: see the README.

## Add a model

Name a model after its Hugging Face repo, without the size, and say how it runs:
`<family>_<version>_<task>_<streaming|offline>`. Folder and C++ namespace use `_`; the id
`arch()` returns (the model id of the API) uses `-` and keeps the version's dot. Example:
[nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
is `src/models/nemotron_3_5_asr_streaming/`, `vwedjat::nemotron_3_5_asr_streaming`, `nemotron-3.5-asr-streaming`.
The `streaming` / `offline` part tells which kind of scheduling the model needs.

1. Create `src/models/<name>/` and copy the layout of an existing model:
   - `<name>.hpp`: `Params` and one class per network, in `namespace vwedjat::<name>`.
   - One `.cpp` per network (`encoder.cpp`, `llm.cpp`, ...).
   - `<name>.cpp`:
     - hparams declared as `Key{"gguf.key", "config.json.path"}`, so both formats load through one
       path. A value in another JSON file of the folder is `"processor_config.json:feature_extractor.n_fft"`;
       a map (vocab, language ids) is `get_str_int_map()`;
     - `matches()`;
     - one `ModelRunner` per stage;
     - the `Model` class, whose `pipeline_config()` lists the stages and their schedulers and
       whose `create_model_runner()` builds the runners;
     - `load_<name>()` at the end.
   - One set of tensor names, the GGUF's when there is a GGUF. A safetensors checkpoint
     that names them otherwise is mapped with `ml.rename(Format::Safetensors, rules)`
     (regex rules, before the first `require`). Shapes may differ by dimensions of size 1.
   - What the reference computes rather than stores (positional encodings, mel filterbanks)
     is computed here too, with `ml.computed(name, shape, data)` for device tensors. If a
     checkpoint also stores it, `ignore_prefix` it and test that the two agree.
2. In `src/models/registry.cpp`, declare `load_<name>` and add it to `kModels`.
3. List the new `.cpp` files in `src/CMakeLists.txt`.
4. In `tests/test_models.cpp`, add a fake checkpoint and check that it is detected.

When two models share a block (attention, conformer, conv), move it to `src/layers/`.
The pipeline, Client and server need no change for a new model.

## Add a scheduler

1. Add a class in `src/scheduling/` that derives from `Scheduler` and implements `select()`.
   Override `generates()` if requests decode after their input ends.
2. Add a value to `SchedulerKind` and handle it in `to_string()` and `make_scheduler()`.
3. Add a case to `tests/test_scheduler.cpp`.

## Port code from another project

Rewrite networks as plain ggml graph code in this layout; don't vendor another
project's runtime. Keep the original license header on every ported file, and note
that the file was modified.

## Conventions

- Follow sglang-omni's names for runtime concepts.
- C++17. Build cleanly with `-Wall -Wextra -Wpedantic`.
- Errors: throw `std::runtime_error` for bad input and checkpoints, and `std::logic_error`
  for code that is not implemented yet.
- Every change keeps `ctest` green. Add tests next to the feature.
- Unfinished code is a `// TODO:` that says what is missing.
