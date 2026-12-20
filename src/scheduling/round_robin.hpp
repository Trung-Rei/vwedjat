#pragma once
// The step of SessionScheduler and StreamingSimpleScheduler: every ready request runs
// once, in `before` order, with `units` of its input (1 in Phase::Decode); one that does
// not `fit` the batch waits for the next step. `plan` sees them all first. The hooks are
// the scheduler's.

#include <vwedjat/scheduler.hpp>

#include <algorithm>
#include <vector>

namespace vwedjat {

template <class IsReady, class Before, class Hold, class Plan, class Units, class Fits>
Clock::duration round_robin(const std::vector<const Request *> & candidates, Clock::time_point now,
                            const SchedulerParams & params, ScheduleBatch & out, IsReady is_ready, Before before,
                            Hold hold, Plan plan, Units units, Fits fits) {
    std::vector<const Request *> ready;
    for (const Request * r : candidates) {
        if (is_ready(*r)) ready.push_back(r);
    }
    if (ready.empty()) return {};
    std::stable_sort(ready.begin(), ready.end(), [&](const Request * a, const Request * b) { return before(*a, *b); });
    const Clock::duration wait = hold(ready, now);
    if (wait > Clock::duration::zero()) return wait;
    plan(ready);

    for (const Request * r : ready) {
        if (int(out.items.size()) >= params.max_batch_size) break;
        const bool    decode = r->phase == Phase::Decode; // end-of-stream flush: takes no input
        const int64_t n      = decode ? 1 : units(*r);
        if (!out.empty() && !fits(out, *r, n)) continue;
        out.items.push_back({r->id, r->slot, r->phase, r->n_past, n});
    }
    return {};
}

} // namespace vwedjat
