// Metrics registry, Prometheus text format, Spans, Chrome trace writer.

#include <vwedjat/metrics.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace vwedjat {
namespace metrics {

namespace {

void atomic_add(std::atomic<double> & a, double v) {
    double cur = a.load();
    while (!a.compare_exchange_weak(cur, cur + v)) {
    }
}

enum class Type { Counter, Gauge, Histogram };

const char * type_name(Type t) {
    switch (t) {
        case Type::Counter:   return "counter";
        case Type::Gauge:     return "gauge";
        case Type::Histogram: return "histogram";
    }
    return "untyped";
}

struct Series {
    Labels                     labels;
    std::unique_ptr<Counter>   counter;
    std::unique_ptr<Gauge>     gauge;
    std::unique_ptr<Histogram> histogram;
};

struct Family {
    Type                                 type;
    std::string                          help;
    std::vector<std::unique_ptr<Series>> series;
};

struct Registry {
    std::mutex                    mu;
    std::vector<std::string>      order; // families in creation order
    std::map<std::string, Family> families;
};

Registry & registry() {
    static Registry r;
    return r;
}

Series & find(const std::string & name, const std::string & help, Type type, const Labels & labels,
              const std::vector<double> * bounds) {
    Registry & r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.families.find(name);
    if (it == r.families.end()) {
        it = r.families.emplace(name, Family{type, help, {}}).first;
        r.order.push_back(name);
    } else if (it->second.type != type) {
        throw std::logic_error("metric " + name + " is a " + type_name(it->second.type) + ", not a " + type_name(type));
    }
    for (auto & s : it->second.series) {
        if (s->labels == labels) return *s;
    }
    auto s = std::make_unique<Series>();
    s->labels = labels;
    switch (type) {
        case Type::Counter:   s->counter   = std::make_unique<Counter>(); break;
        case Type::Gauge:     s->gauge     = std::make_unique<Gauge>(); break;
        case Type::Histogram: s->histogram = std::make_unique<Histogram>(*bounds); break;
    }
    it->second.series.push_back(std::move(s));
    return *it->second.series.back();
}

std::string escape(const std::string & v) {
    std::string out;
    for (char c : v) {
        if (c == '\\')      out += "\\\\";
        else if (c == '"')  out += "\\\"";
        else if (c == '\n') out += "\\n";
        else                out += c;
    }
    return out;
}

std::string label_text(const Labels & labels, const char * extra_key = nullptr, const std::string & extra_value = "") {
    if (labels.empty() && !extra_key) return "";
    std::string out = "{";
    for (size_t i = 0; i < labels.size(); ++i) {
        out += (i ? "," : "") + labels[i].first + "=\"" + escape(labels[i].second) + "\"";
    }
    if (extra_key) out += std::string(labels.empty() ? "" : ",") + extra_key + "=\"" + extra_value + "\"";
    return out + "}";
}

std::string number(double v) {
    if (std::isinf(v)) return v > 0 ? "+Inf" : "-Inf";
    if (std::isnan(v)) return "NaN";
    char buf[32];
    for (int precision = 15; precision <= 17; ++precision) { // shortest text that reads back the same
        std::snprintf(buf, sizeof(buf), "%.*g", precision, v);
        if (std::strtod(buf, nullptr) == v) break;
    }
    return buf;
}

thread_local std::string t_model;
thread_local std::string t_stage;

} // namespace

void Counter::inc(double v) {
    atomic_add(value_, v);
}

void Gauge::inc(double v) {
    atomic_add(value_, v);
}

Histogram::Histogram(std::vector<double> bounds)
    : bounds_(std::move(bounds)), buckets_(new std::atomic<uint64_t>[bounds_.size() + 1]) {
    if (!std::is_sorted(bounds_.begin(), bounds_.end())) throw std::invalid_argument("histogram bounds must increase");
    for (size_t i = 0; i <= bounds_.size(); ++i) buckets_[i].store(0);
}

void Histogram::observe(double v) {
    const size_t i = size_t(std::lower_bound(bounds_.begin(), bounds_.end(), v) - bounds_.begin());
    buckets_[i].fetch_add(1);
    count_.fetch_add(1);
    atomic_add(sum_, v);
}

std::vector<uint64_t> Histogram::counts() const {
    std::vector<uint64_t> out(bounds_.size() + 1);
    for (size_t i = 0; i < out.size(); ++i) out[i] = buckets_[i].load();
    return out;
}

double Histogram::quantile(double q) const {
    return metrics::quantile(bounds_, counts(), q);
}

double quantile(const std::vector<double> & bounds, const std::vector<uint64_t> & c, double q) {
    uint64_t total = 0;
    for (uint64_t n : c) total += n;
    if (total == 0) return 0.0;
    const double rank = q * double(total);
    double seen = 0.0;
    for (size_t i = 0; i < c.size(); ++i) {
        if (seen + double(c[i]) >= rank && c[i] > 0) {
            if (i == bounds.size()) return bounds.empty() ? 0.0 : bounds.back(); // in +Inf: the last bound
            const double lo = i == 0 ? 0.0 : bounds[i - 1];
            return lo + (bounds[i] - lo) * (rank - seen) / double(c[i]);
        }
        seen += double(c[i]);
    }
    return bounds.empty() ? 0.0 : bounds.back();
}

const std::vector<double> & latency_buckets() {
    static const std::vector<double> b = {0.001, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3,
                                          0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 20.0, 30.0, 60.0};
    return b;
}

const std::vector<double> & size_buckets() {
    static const std::vector<double> b = {1, 2, 4, 8, 16, 32, 64, 128, 256};
    return b;
}

Counter & counter(const std::string & name, const std::string & help, const Labels & labels) {
    return *find(name, help, Type::Counter, labels, nullptr).counter;
}

Gauge & gauge(const std::string & name, const std::string & help, const Labels & labels) {
    return *find(name, help, Type::Gauge, labels, nullptr).gauge;
}

Histogram & histogram(const std::string & name, const std::string & help, const Labels & labels,
                      const std::vector<double> & bounds) {
    return *find(name, help, Type::Histogram, labels, &bounds).histogram;
}

std::string render() {
    Registry & r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    std::ostringstream out;
    for (const std::string & name : r.order) {
        const Family & f = r.families.at(name);
        out << "# HELP " << name << ' ' << f.help << '\n' << "# TYPE " << name << ' ' << type_name(f.type) << '\n';
        for (const auto & s : f.series) {
            if (s->counter) out << name << label_text(s->labels) << ' ' << number(s->counter->value()) << '\n';
            if (s->gauge)   out << name << label_text(s->labels) << ' ' << number(s->gauge->value()) << '\n';
            if (s->histogram) {
                const Histogram & h = *s->histogram;
                const std::vector<uint64_t> c = h.counts();
                uint64_t cumulative = 0;
                for (size_t i = 0; i < c.size(); ++i) {
                    cumulative += c[i];
                    const std::string le = i < h.bounds().size() ? number(h.bounds()[i]) : "+Inf";
                    out << name << "_bucket" << label_text(s->labels, "le", le) << ' ' << cumulative << '\n';
                }
                out << name << "_sum" << label_text(s->labels) << ' ' << number(h.sum()) << '\n';
                out << name << "_count" << label_text(s->labels) << ' ' << cumulative << '\n';
            }
        }
    }
    return out.str();
}

std::vector<Sample> snapshot() {
    Registry & r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    std::vector<Sample> out;
    for (const std::string & name : r.order) {
        for (const auto & s : r.families.at(name).series) {
            Sample x;
            x.name   = name;
            x.labels = s->labels;
            if (s->counter) x.value = s->counter->value();
            if (s->gauge)   x.value = s->gauge->value();
            if (s->histogram) {
                x.is_histogram = true;
                x.bounds = s->histogram->bounds();
                x.counts = s->histogram->counts();
                x.sum    = s->histogram->sum();
            }
            out.push_back(std::move(x));
        }
    }
    return out;
}

void set_thread_labels(const std::string & model, const std::string & stage) {
    t_model = model;
    t_stage = stage;
}

Span::Span(const char * name) : name_(name), start_(std::chrono::steady_clock::now()) {}

Span::~Span() {
    const auto end = std::chrono::steady_clock::now();
    // one lookup per (thread, span name): Spans run in hot loops
    thread_local std::map<const char *, Histogram *> cache;
    Histogram *& h = cache[name_];
    if (!h) {
        h = &histogram("vwedjat_model_span_seconds", "Time of a step of the model code",
                       {{"model", t_model}, {"stage", t_stage}, {"span", name_}});
    }
    h->observe(std::chrono::duration<double>(end - start_).count());
    if (trace::enabled()) trace::event(name_, "model", start_, end);
}

} // namespace metrics

namespace trace {

namespace {

struct Writer {
    std::mutex                             mu;
    FILE *                                 file = nullptr;
    std::chrono::steady_clock::time_point  origin;
    std::atomic<bool>                      on{false};
};

Writer & writer() {
    static Writer w;
    return w;
}

uint64_t thread_id() {
    static std::atomic<uint64_t> next{1};
    thread_local uint64_t id = next.fetch_add(1);
    return id;
}

thread_local std::string t_name;

std::string json_string(const std::string & s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        if (c == '\n') { out += "\\n"; continue; }
        out += c;
    }
    return out + "\"";
}

// with w.mu held
void write_thread_name(Writer & w, uint64_t tid, const std::string & name) {
    std::fprintf(w.file, "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":%llu,\"args\":{\"name\":%s}},\n",
                 (unsigned long long) tid, json_string(name).c_str());
}

} // namespace

void start(const std::string & path) {
    Writer & w = writer();
    std::lock_guard<std::mutex> lock(w.mu);
    if (w.file) std::fclose(w.file);
    w.file = std::fopen(path.c_str(), "w");
    if (!w.file) throw std::runtime_error("cannot write the trace " + path);
    w.origin = std::chrono::steady_clock::now();
    std::fputs("[\n", w.file); // JSON array format: the closing bracket is optional
    if (!t_name.empty()) write_thread_name(w, thread_id(), t_name);
    w.on = true;
}

void stop() {
    Writer & w = writer();
    std::lock_guard<std::mutex> lock(w.mu);
    w.on = false;
    if (w.file) {
        std::fputs("{}]\n", w.file);
        std::fclose(w.file);
        w.file = nullptr;
    }
}

bool enabled() {
    return writer().on.load(std::memory_order_relaxed);
}

void event(const char * name, const char * category, std::chrono::steady_clock::time_point start,
           std::chrono::steady_clock::time_point end, const std::string & args) {
    Writer & w = writer();
    if (!w.on) return;
    const uint64_t tid = thread_id();
    std::lock_guard<std::mutex> lock(w.mu);
    if (!w.file) return;
    const double ts  = std::chrono::duration<double, std::micro>(start - w.origin).count();
    const double dur = std::chrono::duration<double, std::micro>(end - start).count();
    std::fprintf(w.file, "{\"name\":%s,\"cat\":\"%s\",\"ph\":\"X\",\"ts\":%.3f,\"dur\":%.3f,\"pid\":1,\"tid\":%llu%s%s},\n",
                 json_string(name).c_str(), category, ts, dur, (unsigned long long) tid,
                 args.empty() ? "" : ",\"args\":", args.c_str());
}

void set_thread_name(const std::string & name) {
    t_name = name;
    Writer & w = writer();
    std::lock_guard<std::mutex> lock(w.mu);
    if (w.file) write_thread_name(w, thread_id(), name);
}

} // namespace trace
} // namespace vwedjat
