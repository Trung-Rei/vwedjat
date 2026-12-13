#pragma once

#include <vwedjat/batch_policy.hpp>

namespace vwedjat {

// Cheap one-shot work (text normalization, tokenization, reference audio features).
//
// - a request is ready once its input is closed
// - whole requests in arrival order, until the batch is full
class SimplePolicy : public BatchPolicy {
public:
    explicit SimplePolicy(const SchedulerParams & params) : params_(params) {}

    const char * name() const override { return "simple"; }
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) override;

private:
    const SchedulerParams params_;
};

} // namespace vwedjat
