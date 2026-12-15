// Full server lifecycle (sglang_omni/serve/launcher.py): load the models, start
// their pipelines, create the clients and the app, serve, stop on shutdown.

#include <vwedjat/serve.hpp>

#include "serve/model_source.hpp"
#include "serve/openai_api.hpp"

#include <vwedjat/metrics.hpp>

#include <httplib.h>

#include <csignal>
#include <cstdio>
#include <exception>

namespace vwedjat {

namespace {
httplib::Server * g_app = nullptr;
}

int launch_server(const ServerArgs & args) {
    std::vector<serve::ServedModel> models;
    try {
        if (args.models.empty()) {
            throw std::invalid_argument("no model given (--model)");
        }
        init_backends();
        if (!args.trace_path.empty()) {
            trace::start(args.trace_path);
            std::printf("tracing to %s\n", args.trace_path.c_str());
        }
        for (const ServerModel & sm : args.models) {
            const std::string path =
                serve::resolve_model_path({sm.model, sm.format, sm.quant}, args.revision, args.download_dir);
            serve::ServedModel m;
            m.name = sm.served_model_name.empty() ? sm.model : sm.served_model_name;
            LoadOptions opts;
            opts.device = args.device;
            m.model  = load_model(path, opts);
            m.runner = std::make_unique<PipelineRunner>(*m.model);
            m.runner->start();
            m.client = std::make_unique<Client>(*m.runner);
            m.chunking = serve::resolve_audio_chunking(m.runner->config(), args.audio_chunking);
            std::printf("loaded %s (%s) from %s: %s\n", m.name.c_str(), m.model->arch(), path.c_str(),
                        m.model->describe().c_str());
            for (const StageConfig & s : m.runner->config().stages) {
                std::printf("  stage %s [%s]%s\n", s.name.c_str(), stage_batch_policy(*m.model, s)->name(),
                            s.next.empty() ? "" : (" -> " + s.next).c_str());
            }
            if (m.chunking.allow_audio_chunking) {
                std::printf("  long audio: chunks of up to %g s, %d at once; up to %s\n", m.chunking.max_audio_clip_s,
                            m.chunking.max_concurrent_chunks,
                            m.chunking.max_total_audio_s > 0
                                ? (std::to_string(int64_t(m.chunking.max_total_audio_s)) + " s").c_str() : "any length");
            }
            models.push_back(std::move(m));
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    httplib::Server app;
    const size_t n_threads = size_t(args.n_threads > 0 ? args.n_threads : 1);
    app.new_task_queue = [n_threads] { return new httplib::ThreadPool(n_threads); };
    app.set_logger([](const httplib::Request & req, const httplib::Response & res) {
        std::printf("%s %s -> %d\n", req.method.c_str(), req.path.c_str(), res.status);
        std::fflush(stdout);
    });
    serve::create_app(app, models, args.enable_metrics, args.webui);

    g_app = &app;
    std::signal(SIGINT,  [](int) { if (g_app) g_app->stop(); });
    std::signal(SIGTERM, [](int) { if (g_app) g_app->stop(); });

    if (!app.bind_to_port(args.host, args.port)) {
        std::fprintf(stderr, "error: cannot listen on %s:%d\n", args.host.c_str(), args.port);
        return 1;
    }
    std::printf("listening on http://%s:%d%s\n", args.host.c_str(), args.port,
                args.enable_metrics ? " (metrics at /metrics)" : "");
    if (args.webui) {
        const bool any = args.host == "0.0.0.0" || args.host == "::";
        std::printf("web UI at http://%s:%d/\n", any ? "localhost" : args.host.c_str(), args.port);
    }
    std::fflush(stdout);
    app.listen_after_bind();
    g_app = nullptr;

    // clients first, then pipelines (their threads), then models
    for (auto & m : models) {
        m.client.reset();
        m.runner->stop();
    }
    trace::stop();
    return 0;
}

} // namespace vwedjat
