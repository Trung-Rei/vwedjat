#pragma once

#include <vwedjat/batch_policy.hpp>

namespace vwedjat {

// TTS autoregressive LLM (CosyVoice3), continuous batching like llama-server.
//
// - every decoding request generates one token per step, so audio keeps flowing
// - the remaining budget goes to prefill (text prompts), at most prefill_chunk
//   tokens per request per step, so a long prompt cannot stall decoding
// - a request decodes until the model calls finish() (end-of-speech token)
class OmniPolicy : public BatchPolicy {
public:
    explicit OmniPolicy(const SchedulerParams & params) : params_(params) {}

    const char * name() const override { return "omni"; }
    bool decodes() const override { return true; }
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) override;

private:
    const SchedulerParams params_;
};

} // namespace vwedjat
