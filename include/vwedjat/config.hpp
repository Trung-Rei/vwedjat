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
};

} // namespace vwedjat
