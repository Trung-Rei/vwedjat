#pragma once

#include <vwedjat/batch_policy.hpp>

namespace vwedjat {

// Speech tokens -> audio (CosyVoice3 flow matching + HiFi-GAN).
//
// - the first chunk of a request is small (first_chunk) so the user hears audio early;
//   later chunks are bigger (chunk) for throughput
// - a request is ready once its next chunk is buffered, or its closed tail is
// - one chunk per request per step: the vocoder keeps causal state between chunks
// - round-robin across requests, like Session; lengths may differ (TODO: pad or group)
class StreamingVocoderPolicy : public BatchPolicy {
public:
    explicit StreamingVocoderPolicy(const SchedulerParams & params) : params_(params) {}

    const char * name() const override { return "streaming_vocoder"; }
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) override;

private:
    const SchedulerParams params_;
};

} // namespace vwedjat
