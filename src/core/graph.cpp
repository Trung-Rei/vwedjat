#include "core/graph.hpp"

#include <stdexcept>
#include <string>
#include <thread>

namespace vwedjat {

namespace {

void set_threads(ggml_backend_t backend, int n_threads) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) return;
    auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (fn) fn(backend, n_threads);
}

} // namespace

GraphRunner::GraphRunner(ggml_backend_dev_t device, int n_threads) : device_(device) {
    if (n_threads <= 0) {
        n_threads = int(std::thread::hardware_concurrency());
        if (n_threads <= 0) n_threads = 4;
    }
    ggml_backend_t main = ggml_backend_dev_init(device, nullptr);
    if (!main) {
        throw std::runtime_error(std::string("cannot initialize device ") + ggml_backend_dev_name(device));
    }
    backends_.push_back(main);
    if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!cpu) {
            ggml_backend_free(main);
            throw std::runtime_error("cannot initialize the CPU backend");
        }
        backends_.push_back(cpu);
    }
    for (ggml_backend_t b : backends_) set_threads(b, n_threads);

    sched_ = ggml_backend_sched_new(backends_.data(), nullptr, int(backends_.size()), kMaxNodes,
                                    /*parallel =*/ false, /*op_offload =*/ true);
    meta_.resize(ggml_tensor_overhead() * kMaxNodes + ggml_graph_overhead_custom(kMaxNodes, false));
}

GraphRunner::~GraphRunner() {
    if (ctx_) ggml_free(ctx_);
    if (sched_) ggml_backend_sched_free(sched_);
    for (ggml_backend_t b : backends_) ggml_backend_free(b);
}

ggml_context * GraphRunner::begin() {
    if (ctx_) ggml_free(ctx_);
    ggml_init_params params = {meta_.size(), meta_.data(), /*no_alloc =*/ true};
    ctx_ = ggml_init(params);
    ggml_backend_sched_reset(sched_);
    return ctx_;
}

ggml_cgraph * GraphRunner::graph(ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_, kMaxNodes, false);
    ggml_build_forward_expand(gf, out);
    return gf;
}

void GraphRunner::alloc(ggml_cgraph * gf) {
    if (!ggml_backend_sched_alloc_graph(sched_, gf)) {
        throw std::runtime_error(std::string("cannot allocate a graph on ") + ggml_backend_dev_name(device_));
    }
}

void GraphRunner::compute(ggml_cgraph * gf) {
    if (ggml_backend_sched_graph_compute(sched_, gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("graph compute failed on ") + ggml_backend_dev_name(device_));
    }
}

} // namespace vwedjat
