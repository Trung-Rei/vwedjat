#pragma once

// Pipeline configuration (sglang_omni/config/schema.py): the stages of a model,
// how each one batches, and how they connect.
//
//   nemotron-3.5-asr-streaming:  asr [session]
//   cosyvoice-3-tts-streaming:  preprocessing [simple] -> tts_engine [omni] -> vocoder [streaming_vocoder]

#include <vwedjat/scheduler.hpp>

#include <string>
#include <vector>

namespace vwedjat {

struct StageConfig {
    std::string     name;
    SchedulerKind   scheduler; // default batch policy; Model::create_batch_policy may replace it
    SchedulerParams params;
    std::string     next; // empty = terminal stage, its output goes to the client
};

struct PipelineConfig {
    std::vector<StageConfig> stages; // stages[0] is the entry stage

    // The model's side of long-audio transcription (sglang-omni's PipelineConfig class
    // variables): whether the server may split an upload into chunks, each a request of
    // its own, and join their texts. A model whose input is whole utterances opts in.
    bool   allow_audio_chunking = false;
    double max_native_clip_s    = 0;   // longest audio one request may hold; 0 = no limit
    double min_tail_s           = 0.5; // shortest last chunk worth transcribing
};

// The operator's side of long-audio transcription (sglang_omni/config/schema.py
// AudioChunkingConfig), for the models that allow it.
struct AudioChunkingConfig {
    double max_audio_clip_s      = 30;   // longest chunk
    double max_total_audio_s     = 3600; // longer uploads are refused; 0 = no limit
    int    max_concurrent_chunks = 8;    // chunks of one upload in flight at once
};

} // namespace vwedjat
