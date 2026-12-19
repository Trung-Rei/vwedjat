#pragma once
// The default schedulers, after sglang-omni's (sglang_omni/scheduling/). A stage runs the
// one its StageConfig::scheduler names.
//
// A model that batches differently derives from that scheduler in its own folder,
// overrides the hooks it needs and returns it from Model::create_scheduler(). These
// classes and Scheduler stay the same for every model; select() is final in each, so a
// subclass changes the hooks, not the steps. Name it <Model><Kind>Scheduler:
//
//     class MyModelPaddedScheduler : public SimpleScheduler {
//     public:
//         using SimpleScheduler::SimpleScheduler;
//         const char * name() const override { return "my_model_padded_scheduler"; }
//     protected:
//         bool fits(const ScheduleBatch & batch, const Request & r) const override { ... }
//     };
//
//     Scheduler
//       SimpleScheduler
//       StreamingSimpleScheduler
//         SessionScheduler
//         StreamingVocoderScheduler
//       OmniScheduler

#include <vwedjat/scheduler.hpp>

#include <memory>
#include <vector>

namespace vwedjat {

class Model;
struct StageConfig;

// Whole requests in arrival order: preprocessing, one-shot encoders. Each step takes the
// ready requests in arrival order, all of each one's input, while they fit.
class SimpleScheduler : public Scheduler {
public:
    explicit SimpleScheduler(const SchedulerParams & params) : Scheduler(params) {}
    const char * name() const override { return "simple_scheduler"; }

protected:
    // may run: all its input has come
    virtual bool is_ready(const Request & r) const { return r.input_closed; }
    // whether `r` joins `batch` (never empty). The first request that does not ends the
    // batch, so a long one is not passed over. Default: within max_batch_units.
    virtual bool fits(const ScheduleBatch & batch, const Request & r) const;
    // `ready`: the requests that may run, never empty. How long to wait for more before
    // running them; zero runs now.
    virtual Clock::duration hold(const std::vector<const Request *> & /*ready*/, Clock::time_point /*now*/) const {
        return {};
    }

private:
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) final;
};

// Input a stage receives a bit at a time within one request: the chunks the stage before
// emits. Each step runs every ready request once, in before() order, with step_units()
// of its input; a request ends once its input is closed and consumed.
class StreamingSimpleScheduler : public Scheduler {
public:
    explicit StreamingSimpleScheduler(const SchedulerParams & params) : Scheduler(params) {}
    const char * name() const override { return "streaming_simple_scheduler"; }

protected:
    // may run: it has input, or it is in Phase::Decode
    virtual bool is_ready(const Request & r) const { return r.phase == Phase::Decode || r.n_pending > 0; }
    // the units a ready request runs this step, 1..n_pending. Default: all it has.
    virtual int64_t step_units(const Request & r) const { return r.n_pending; }
    // the order ready requests run in (a stable sort). Default: longest since it last ran first.
    virtual bool before(const Request & a, const Request & b) const { return a.last_step < b.last_step; }
    // whether an item of `n` units of `r` (1 in Phase::Decode) may join `batch`; one that
    // may not waits for the next step. Default: any.
    virtual bool joins(const ScheduleBatch & /*batch*/, const Request & /*r*/, int64_t /*n*/) const { return true; }
    // as SimpleScheduler::hold; `ready` is in before() order
    virtual Clock::duration hold(const std::vector<const Request *> & /*ready*/, Clock::time_point /*now*/) const {
        return {};
    }

private:
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) final;
};

// A stream with state across steps: cache-aware streaming ASR.
//
// - ready once a full chunk (params.chunk) is buffered, or its last, shorter one is
// - one chunk per stream per step: chunk k+1 needs the cache chunk k wrote
// - only chunks of the same length share a batch, so the graph keeps one shape
// - once the input is closed and consumed, the stream gets Decode items (n_units = 1)
//   until the runner calls finish(): the encoder's lookahead still holds audio that only
//   a flush with padding decodes
class SessionScheduler : public StreamingSimpleScheduler {
public:
    explicit SessionScheduler(const SchedulerParams & params) : StreamingSimpleScheduler(params) {}
    const char * name() const override { return "session_scheduler"; }

protected:
    bool    decodes() const override { return true; }
    bool    is_ready(const Request & r) const override;
    int64_t step_units(const Request & r) const override;
    bool    joins(const ScheduleBatch & batch, const Request & r, int64_t n) const override;
};

// Speech tokens -> audio. A request's first chunk is small (params.first_chunk) so that
// audio starts early; later ones are params.chunk. Requests with no audio out yet go
// first, then the one that waited longest.
class StreamingVocoderScheduler : public StreamingSimpleScheduler {
public:
    explicit StreamingVocoderScheduler(const SchedulerParams & params) : StreamingSimpleScheduler(params) {}
    const char * name() const override { return "streaming_vocoder_scheduler"; }

protected:
    // the chunk of `r` this step
    virtual int64_t chunk_of(const Request & r) const;

    bool    is_ready(const Request & r) const override;
    int64_t step_units(const Request & r) const override;
    bool    before(const Request & a, const Request & b) const override;
};

// Autoregressive generation: the TTS LLM. Each step gives one Decode unit to every
// decoding request first, then chunked prefill with what is left of max_batch_units. A
// request decodes until the runner calls finish() (end-of-speech token).
class OmniScheduler : public Scheduler {
public:
    explicit OmniScheduler(const SchedulerParams & params) : Scheduler(params) {}
    const char * name() const override { return "omni_scheduler"; }

protected:
    bool decodes() const override { return true; }
    // prefill units of `r` this step, before the batch budget cuts them. Default: up to
    // params.prefill_chunk.
    virtual int64_t prefill_units(const Request & r) const;

private:
    Clock::duration select(const std::vector<const Request *> & ready, Clock::time_point now,
                           ScheduleBatch & out) final;
};

// the default scheduler of `kind`
std::unique_ptr<Scheduler> make_scheduler(SchedulerKind kind, const SchedulerParams & params = {});

// The scheduler a stage of `model` runs: the model's own (Model::create_scheduler), else
// the default of stage.scheduler. The model's own must derive from that default.
std::unique_ptr<Scheduler> stage_scheduler(const Model & model, const StageConfig & stage);

} // namespace vwedjat
