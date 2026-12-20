#pragma once
// Hooks for the SessionScheduler of a model that runs each stream in fixed chunks through a
// cache kept in its slot: cache-aware streaming ASR. The model's scheduler calls them from
// its overrides, with params().chunk:
//
//     bool    is_ready(const Request & r) const override { return chunked_session::is_ready(r, params().chunk); }
//     int64_t step_units(const Request & r) const override { return chunked_session::step_units(r, params().chunk); }
//     bool    fits(const ScheduleBatch & b, const Request & r, int64_t n) const override {
//         return chunked_session::same_length(b, r, n) && SessionScheduler::fits(b, r, n);
//     }

#include <vwedjat/scheduler.hpp>

#include <algorithm>

namespace vwedjat::chunked_session {

// ready once a full chunk is buffered, or its last, shorter one is; in Decode, to flush
inline bool is_ready(const Request & r, int64_t chunk) {
    return r.phase == Phase::Decode || r.n_pending >= chunk || (r.input_closed && r.n_pending > 0);
}

// one chunk a step: chunk k+1 needs the cache chunk k wrote
inline int64_t step_units(const Request & r, int64_t chunk) {
    return std::min(chunk, r.n_pending);
}

// only chunks of the same length share a batch, so that the graph keeps one shape
inline bool same_length(const ScheduleBatch & batch, const Request & r, int64_t n) {
    if (r.phase == Phase::Decode) return true;
    for (const BatchItem & item : batch.items) {
        if (item.phase == Phase::Prefill) return item.n_units == n;
    }
    return true;
}

} // namespace vwedjat::chunked_session
