#include <vwedjat/schedulers.hpp>

#include "scheduling/round_robin.hpp"

namespace vwedjat {

bool StreamingSimpleScheduler::fits(const ScheduleBatch & batch, const Request & /*r*/, int64_t n) const {
    return batch.n_units() + n <= params().max_batch_units;
}

Clock::duration StreamingSimpleScheduler::select(const std::vector<const Request *> & ready, Clock::time_point now,
                                                 ScheduleBatch & out) {
    return round_robin(
        ready, now, params(), out, [this](const Request & r) { return is_ready(r); },
        [this](const Request & a, const Request & b) { return before(a, b); },
        [this](const std::vector<const Request *> & rs, Clock::time_point t) { return hold(rs, t); },
        [this](const std::vector<const Request *> & rs) { plan(rs); },
        [this](const Request & r) { return step_units(r); },
        [this](const ScheduleBatch & b, const Request & r, int64_t n) { return fits(b, r, n); });
}

} // namespace vwedjat
