#pragma once

// Runs ggml graphs on one device, with the CPU as fallback for the ops that
// device does not support. One per thread: the stage thread that owns a runner.
//
//     GraphRunner gr(weights.device());
//     ggml_context * ctx = gr.begin();          // metadata only, valid until the next begin()
//     ggml_tensor  * x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
//     ggml_set_input(x);
//     ggml_tensor  * y   = ...;                 // ops on x and on weight tensors
//     ggml_set_output(y);
//     ggml_cgraph  * gf  = gr.graph(y);
//     gr.alloc(gf);                             // inputs get memory here
//     ggml_backend_tensor_set(x, data, 0, ggml_nbytes(x));
//     gr.compute(gf);
//     ggml_backend_tensor_get(y, out, 0, ggml_nbytes(y));
//
// Tensors that already have a buffer (weights, persistent state) are used in place.

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <vector>

namespace vwedjat {

class GraphRunner {
public:
    static constexpr size_t kMaxNodes = 16384;

    // n_threads <= 0: every CPU this process may use (effective_cpu_count()), for the CPU backends
    explicit GraphRunner(ggml_backend_dev_t device, int n_threads = 0);
    ~GraphRunner();
    GraphRunner(const GraphRunner &) = delete;
    GraphRunner & operator=(const GraphRunner &) = delete;

    ggml_backend_dev_t device() const { return device_; }

    ggml_context * begin();                      // frees the previous graph's metadata
    ggml_cgraph *  graph(ggml_tensor * out);     // graph of `out` (expand more with ggml_build_forward_expand)
    void           alloc(ggml_cgraph * gf);      // throws std::runtime_error
    void           compute(ggml_cgraph * gf);    // throws std::runtime_error

private:
    ggml_backend_dev_t          device_  = nullptr;
    std::vector<ggml_backend_t> backends_;       // device first, then the CPU unless the device is the CPU
    ggml_backend_sched_t        sched_   = nullptr;
    std::vector<uint8_t>        meta_;           // tensor and graph metadata of the current graph
    ggml_context *              ctx_     = nullptr;
};

} // namespace vwedjat
