#pragma once

// Metrics and tracing, process-wide (sglang's srt/metrics, sglang-omni's profiler).
//
// Metrics: Prometheus counters, gauges and histograms named "vwedjat_<name>", always
// on and cheap (atomics). The runtime records requests and stage batches; model code
// times its own steps with a Span. `vwedjat serve --enable-metrics` serves
// render() at GET /metrics; `vwedjat bench` reads them directly.
//
//     auto & c = metrics::counter("vwedjat_num_requests_total", "Requests received", {{"model", "nemotron-3.5-asr-streaming"}});
//     c.inc();
//
// Tracing: with trace::start(path), every Span (and every stage batch) also becomes
// an event of a Chrome trace file, for https://ui.perfetto.dev or chrome://tracing.
//
//     void Encoder::forward(...) {
//         metrics::Span span("encoder");   // histogram vwedjat_model_span_seconds{model, stage, span="encoder"}
//         ...
//     }

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat {
namespace metrics {

using Labels = std::vector<std::pair<std::string, std::string>>;

class Counter {
public:
    void   inc(double v = 1.0);
    double value() const { return value_.load(); }

private:
    std::atomic<double> value_{0.0};
};

class Gauge {
public:
    void   set(double v) { value_.store(v); }
    void   inc(double v = 1.0);
    void   dec(double v = 1.0) { inc(-v); }
    double value() const { return value_.load(); }

private:
    std::atomic<double> value_{0.0};
};

class Histogram {
public:
    explicit Histogram(std::vector<double> bounds); // upper bounds, increasing; +Inf is implicit

    void observe(double v);

    const std::vector<double> & bounds() const { return bounds_; }
    std::vector<uint64_t> counts() const;        // per bucket, not cumulative; last = +Inf
    uint64_t count() const { return count_.load(); }
    double   sum()   const { return sum_.load(); }
    double   mean()  const { return count() ? sum() / double(count()) : 0.0; }
    double   quantile(double q) const;           // estimated within a bucket, as Prometheus does

private:
    std::vector<double>                   bounds_;
    std::unique_ptr<std::atomic<uint64_t>[]> buckets_;
    std::atomic<uint64_t>                 count_{0};
    std::atomic<double>                   sum_{0.0};
};

// seconds: 1 ms .. 60 s
const std::vector<double> & latency_buckets();
// 1, 2, 4, ... 256
const std::vector<double> & size_buckets();

// The series of `name` with these labels, created on first use. The references stay
// valid for the life of the process; look them up once, not on every update.
// A name keeps the type and help it was first created with.
Counter &   counter  (const std::string & name, const std::string & help, const Labels & labels = {});
Gauge &     gauge    (const std::string & name, const std::string & help, const Labels & labels = {});
Histogram & histogram(const std::string & name, const std::string & help, const Labels & labels = {},
                      const std::vector<double> & bounds = latency_buckets());

// Prometheus text exposition format 0.0.4, every series
std::string render();

// Every series as it is now, e.g. to report the difference over a benchmark run.
struct Sample {
    std::string           name;
    Labels                labels;
    bool                  is_histogram = false;
    double                value = 0.0;   // counter, gauge
    std::vector<double>   bounds;        // histogram
    std::vector<uint64_t> counts;        // per bucket, last = +Inf
    double                sum = 0.0;
};
std::vector<Sample> snapshot();

// q-quantile of bucketed counts, interpolated within the bucket
double quantile(const std::vector<double> & bounds, const std::vector<uint64_t> & counts, double q);

// The model and stage of the calling thread; Spans use them as labels. A stage
// thread sets them before running its model.
void set_thread_labels(const std::string & model, const std::string & stage);

// Times a scope: observes its duration in vwedjat_model_span_seconds{model, stage, span},
// and writes a trace event when tracing.
class Span {
public:
    explicit Span(const char * name);
    ~Span();
    Span(const Span &) = delete;
    Span & operator=(const Span &) = delete;

private:
    const char *                          name_;
    std::chrono::steady_clock::time_point start_;
};

} // namespace metrics

namespace trace {

// Writes a Chrome trace (JSON array format) to `path` until stop(). Throws
// std::runtime_error when the file cannot be created.
void start(const std::string & path);
void stop();
bool enabled();

// A complete event ("ph": "X") on the calling thread. args: a JSON object or empty.
void event(const char * name, const char * category, std::chrono::steady_clock::time_point start,
           std::chrono::steady_clock::time_point end, const std::string & args = "");

void set_thread_name(const std::string & name); // shown as the thread's row

} // namespace trace
} // namespace vwedjat
