#include "serve/openai_api.hpp"

#include "serve/audio.hpp"
#include "serve/openapi.hpp"
#include "serve/protocol.hpp"
#include "serve/webui.hpp"

#include <vwedjat/metrics.hpp>

#include <httplib.h>

#include <atomic>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>

namespace vwedjat::serve {

using nlohmann::json;

namespace {

void send_json(httplib::Response & res, const json & body, int status = 200) {
    res.status = status;
    res.set_content(body.dump(), "application/json");
}

void send_error(httplib::Response & res, const std::string & message, int status) {
    send_json(res, error_response(message, status), status);
}

// a failed request: 501 while the model code is a TODO, 500 otherwise
void send_failure(httplib::Response & res, const std::string & error) {
    send_error(res, error, error.find("not implemented") != std::string::npos ? 501 : 500);
}

std::string sse(const json & event) {
    return "data: " + event.dump() + "\n\n";
}

// The model named in the request (by its served name or its architecture) when it
// serves this task, otherwise the first one that does, so clients sending
// "whisper-1" or "tts-1" still work.
ServedModel * pick_model(std::vector<ServedModel> & models, Task task, const std::string & name) {
    ServedModel * first = nullptr;
    for (auto & m : models) {
        if (m.model->task() != task) continue;
        if (name == m.name || name == m.model->arch()) return &m;
        if (!first) first = &m;
    }
    return first;
}

// A place among the model's running requests (Admission), waiting for one while the
// queue has room; null, with HTTP 503 sent, when it is full.
std::string busy_message(const ServedModel & m) {
    return "the server is busy: " + std::to_string(m.admission->max_running()) + " requests of " + m.name +
           " running and " + std::to_string(m.admission->max_queued()) + " waiting; retry later";
}

std::shared_ptr<void> admit(ServedModel & m, httplib::Response * res) {
    if (!m.admission) return std::make_shared<int>(0);
    std::shared_ptr<void> place = m.admission->enter();
    if (!place && res) send_error(*res, busy_message(m), 503);
    return place;
}

// Output of a request read on a streaming response. The first item is read before
// the response starts, so that a failure still gets a proper status code.
struct OpenStream {
    Client *              client;
    std::string           request_id;
    StreamItem            first;
    bool                  first_pending = true;
    std::string           text;  // transcription so far
    std::shared_ptr<void> place; // among the model's running requests, while the response lasts

    StreamItem next() {
        if (first_pending) {
            first_pending = false;
            return std::move(first);
        }
        return client->recv(request_id);
    }
};

// The chunks of a long upload (transcription_chunking), each a request of its own, up
// to max_in_flight of them at once, read in order. A silent chunk is not decoded.
struct ChunkedTranscription {
    Client *                                    client = nullptr;
    std::vector<float>                          pcm;
    int                                         sample_rate = 0;
    std::vector<ChunkSpan>                      spans;
    std::string                                 language;
    int                                         max_in_flight = 1;
    size_t                                      next_submit = 0, next_read = 0;
    std::deque<std::pair<size_t, std::string>>  in_flight; // span index, request id
    std::string                                 text;      // transcript so far
    std::shared_ptr<void>                       place;     // among the model's running requests

    bool done() const { return next_read == spans.size(); }

    // the text of the next chunk; `error` is set when it failed, and the rest is aborted
    std::string next(std::string & error) {
        fill();
        const size_t i = next_read++;
        if (!spans[i].has_speech) return "";
        const std::string id = in_flight.front().second;
        in_flight.pop_front();
        std::string out;
        for (;;) {
            StreamItem item = client->recv(id);
            if (!item.error.empty()) {
                char where[96];
                std::snprintf(where, sizeof where, "transcription failed for chunk %zu (%.1fs-%.1fs): ", i,
                              double(spans[i].start) / sample_rate, double(spans[i].end) / sample_rate);
                error = where + item.error;
                abort();
                return "";
            }
            out += item.data.text;
            if (item.done) break;
        }
        fill();
        return out;
    }

    void abort() {
        for (const auto & f : in_flight) client->abort(f.second);
        in_flight.clear();
    }

    // submits chunks in order while fewer than max_in_flight are
    void fill() {
        while (next_submit < spans.size() && int(in_flight.size()) < max_in_flight) {
            const ChunkSpan & s = spans[next_submit];
            if (s.has_speech) {
                OmniRequest request;
                request.inputs.pcm.assign(pcm.begin() + s.start, pcm.begin() + s.end);
                if (!language.empty()) request.params["language"] = language;
                in_flight.emplace_back(next_submit, client->submit(request));
            }
            ++next_submit;
        }
    }
};

void send_transcript(httplib::Response & res, const std::string & text, const std::string & response_format) {
    if (response_format == "text") {
        res.set_content(text, "text/plain; charset=utf-8");
    } else {
        send_json(res, {{"text", text}});
    }
}

void transcribe_chunks(std::shared_ptr<ChunkedTranscription> st, bool stream, const std::string & response_format,
                       httplib::Response & res) {
    // the first chunk before the response starts, so that a failure still gets a status code
    std::string error;
    std::string first = st->next(error);
    if (!error.empty()) return send_failure(res, error);

    if (!stream) {
        append_transcript_part(st->text, first);
        while (!st->done()) {
            const std::string part = st->next(error);
            if (!error.empty()) return send_failure(res, error);
            append_transcript_part(st->text, part);
        }
        return send_transcript(res, st->text, response_format);
    }

    auto pending = std::make_shared<std::optional<std::string>>(std::move(first));
    res.set_chunked_content_provider("text/event-stream",
        [st, pending](size_t, httplib::DataSink & sink) {
            std::string part, error;
            if (*pending) {
                part = std::move(**pending);
                pending->reset();
            } else {
                part = st->next(error);
            }
            std::string out;
            if (!error.empty()) {
                out = sse({{"type", "error"}, {"error", {{"message", error}}}});
            } else {
                const std::string delta = append_transcript_part(st->text, part);
                if (!delta.empty()) out += sse({{"type", "transcript.text.delta"}, {"delta", delta}});
                if (st->done()) out += sse({{"type", "transcript.text.done"}, {"text", st->text}});
            }
            if (!out.empty() && !sink.write(out.data(), out.size())) return false;
            if (!error.empty() || st->done()) sink.done();
            return true;
        },
        [st](bool success) {
            if (!success) st->abort(); // client went away
        });
}

//
// POST /v1/audio/transcriptions
//

void transcriptions(std::vector<ServedModel> & models, const httplib::Request & req, httplib::Response & res) {
    SpeechToTextForm form;
    auto field = [&](const char * key, const std::string & fallback) {
        return req.form.has_field(key) ? req.form.get_field(key) : fallback;
    };
    if (req.form.has_file("file")) form.file = req.form.get_file("file").content;
    form.model           = field("model", "");
    form.language        = field("language", "");
    form.response_format = field("response_format", "json");
    form.stream          = field("stream", "false") == "true";

    ServedModel *          m      = nullptr;
    Client *               client = nullptr;
    Audio                  audio;
    std::vector<ChunkSpan> spans;
    try {
        form.validate();
        m = pick_model(models, Task::ASR, form.model);
        if (!m) throw ProtocolError("no ASR model is loaded");
        client = m->client.get();
        audio = decode_wav(form.file);
        if (audio.sample_rate != int(client->model().sample_rate())) { // TODO: resample
            throw ProtocolError("expected " + std::to_string(client->model().sample_rate()) +
                                " Hz audio, got " + std::to_string(audio.sample_rate));
        }
        const double duration = double(audio.samples.size()) / audio.sample_rate;
        if (needs_chunking(duration, m->chunking)) {
            check_total_duration(duration, m->chunking);
            spans = plan_audio_chunks(audio.samples, audio.sample_rate, m->chunking);
        }
    } catch (const std::exception & e) {
        return send_error(res, e.what(), 400);
    }

    std::shared_ptr<void> place = admit(*m, &res);
    if (!place) return;
    if (!spans.empty()) {
        auto st           = std::make_shared<ChunkedTranscription>();
        st->client        = client;
        st->pcm           = std::move(audio.samples);
        st->sample_rate   = audio.sample_rate;
        st->spans         = std::move(spans);
        st->language      = form.language;
        st->max_in_flight = m->chunking.max_concurrent_chunks;
        st->place         = std::move(place);
        return transcribe_chunks(st, form.stream, form.response_format, res);
    }

    OmniRequest request;
    request.inputs.pcm = std::move(audio.samples);
    if (!form.language.empty()) request.params["language"] = form.language;
    auto st = std::make_shared<OpenStream>(OpenStream{client, client->submit(request), {}, true, "", std::move(place)});
    st->first = client->recv(st->request_id);
    if (!st->first.error.empty()) {
        return send_failure(res, st->first.error);
    }

    if (!form.stream) {
        std::string text;
        for (;;) {
            StreamItem item = st->next();
            if (!item.error.empty()) return send_failure(res, item.error);
            text += item.data.text;
            if (item.done) break;
        }
        return send_transcript(res, text, form.response_format);
    }

    res.set_chunked_content_provider("text/event-stream",
        [st](size_t, httplib::DataSink & sink) {
            const StreamItem item = st->next();
            std::string out;
            if (!item.data.text.empty()) {
                st->text += item.data.text;
                out += sse({{"type", "transcript.text.delta"}, {"delta", item.data.text}});
            }
            if (item.done) {
                out += item.error.empty() ? sse({{"type", "transcript.text.done"}, {"text", st->text}})
                                          : sse({{"type", "error"}, {"error", {{"message", item.error}}}});
            }
            if (!out.empty() && !sink.write(out.data(), out.size())) return false;
            if (item.done) sink.done();
            return true;
        },
        [st](bool success) {
            if (!success) st->client->abort(st->request_id); // client went away
        });
}

//
// POST /v1/audio/speech
//

void speech(std::vector<ServedModel> & models, const httplib::Request & req, httplib::Response & res) {
    CreateSpeechRequest body;
    ServedModel * m = nullptr;
    try {
        body = CreateSpeechRequest::from_json(req.body);
        m    = pick_model(models, Task::TTS, body.model);
        if (!m) throw ProtocolError("no TTS model is loaded");
    } catch (const std::exception & e) {
        return send_error(res, e.what(), 400);
    }
    Client * client = m->client.get();
    std::shared_ptr<void> place = admit(*m, &res);
    if (!place) return;

    OmniRequest request;
    request.inputs.text = body.input;
    if (!body.voice.empty()) request.params["voice"] = body.voice;
    auto st = std::make_shared<OpenStream>(OpenStream{client, client->submit(request), {}, true, "", std::move(place)});
    st->first = client->recv(st->request_id);
    if (!st->first.error.empty()) {
        return send_failure(res, st->first.error);
    }
    const int sample_rate = int(client->model().sample_rate());

    if (!body.stream) {
        std::vector<float> pcm;
        for (;;) {
            StreamItem item = st->next();
            if (!item.error.empty()) return send_failure(res, item.error);
            pcm.insert(pcm.end(), item.data.pcm.begin(), item.data.pcm.end());
            if (item.done) break;
        }
        if (body.response_format == "pcm") {
            res.set_header("X-Sample-Rate", std::to_string(sample_rate));
            res.set_content(encode_pcm16(pcm), "audio/pcm");
        } else {
            res.set_content(encode_wav(pcm, sample_rate), "audio/wav");
        }
        return;
    }

    // stream: raw 16-bit little-endian mono PCM, chunk by chunk
    res.set_header("X-Sample-Rate", std::to_string(sample_rate));
    res.set_chunked_content_provider("audio/pcm",
        [st](size_t, httplib::DataSink & sink) {
            const StreamItem item = st->next();
            if (!item.error.empty()) return false; // headers are sent; cut the stream
            const std::string bytes = encode_pcm16(item.data.pcm);
            if (!bytes.empty() && !sink.write(bytes.data(), bytes.size())) return false;
            if (item.done) sink.done();
            return true;
        },
        [st](bool success) {
            if (!success) st->client->abort(st->request_id);
        });
}

// GET /v1/realtime: a WebSocket with OpenAI Realtime events. The model's task picks
// the flow: live transcription (ASR) or a live conversation (S2S). Audio in is mono
// PCM16 at the model's sample rate (session.created says which), not OpenAI's 24 kHz,
// as the server does not resample yet.

json realtime_error(const std::string & message) {
    return {{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", message}}}};
}

// The model named, if it is an ASR or S2S model; otherwise the first ASR model, then
// the first S2S model.
ServedModel * pick_realtime_model(std::vector<ServedModel> & models, const std::string & name) {
    for (auto & m : models) {
        const Task task = m.model->task();
        if ((task == Task::ASR || task == Task::S2S) && (name == m.name || name == m.model->arch())) return &m;
    }
    ServedModel * asr = pick_model(models, Task::ASR, name);
    return asr ? asr : pick_model(models, Task::S2S, name);
}

// Reads the client's audio, input_audio_buffer.append {audio: base64 PCM16} or a binary
// frame of raw PCM16, and hands it to `append`. Returns true at input_audio_buffer.commit,
// false when the connection ends first. A bad event gets an error event and is skipped.
bool read_audio(httplib::ws::WebSocket & ws, const std::function<void(std::vector<float>)> & append) {
    std::string msg;
    for (;;) {
        const httplib::ws::ReadResult r = ws.read(msg);
        if (r == httplib::ws::Fail) return false;
        try {
            if (r == httplib::ws::Binary) {
                std::vector<float> pcm = decode_pcm16(msg);
                if (!pcm.empty()) append(std::move(pcm));
            } else if (r == httplib::ws::Text) {
                const json event = json::parse(msg);
                const std::string type = event.value("type", "");
                if (type == "input_audio_buffer.append") {
                    std::vector<float> pcm = decode_pcm16(decode_base64(event.at("audio").get<std::string>()));
                    if (!pcm.empty()) append(std::move(pcm));
                } else if (type == "input_audio_buffer.commit") {
                    return true;
                } else if (type != "session.update" && type != "transcription_session.update") {
                    ws.send(realtime_error("unsupported event type '" + type + "'").dump());
                }
            }
        } catch (const std::exception & e) {
            ws.send(realtime_error(e.what()).dump());
        }
    }
}

// Live transcription:
//   client  input_audio_buffer.append, or binary PCM16; input_audio_buffer.commit when
//           the speaker is done
//   server  transcription_session.created; conversation.item.input_audio_transcription.delta
//           as text is decoded; ...completed with the whole transcript; error
// One utterance per connection.
// TODO: several utterances per connection (server VAD), and input_audio_transcription.model in session.update
void transcribe_live(ServedModel & m, httplib::ws::WebSocket & ws) {
    auto send = [&ws](const json & event) { ws.send(event.dump()); };
    const std::shared_ptr<void> place = admit(m, nullptr);
    if (!place) {
        send(realtime_error(busy_message(m)));
        ws.close();
        return;
    }
    Client &          client = *m.client;
    const std::string id     = client.open_session();
    const std::string item   = "item_" + id;
    send({{"type", "transcription_session.created"},
          {"session", {{"model", m.name}, {"input_audio_format", "pcm16"}, {"input_sample_rate", m.model->sample_rate()}}}});

    // text goes out as it is decoded, while audio keeps coming in
    std::thread out([&] {
        std::string text;
        for (;;) {
            const StreamItem it = client.recv(id);
            if (!it.error.empty()) {
                send(realtime_error(it.error));
                break;
            }
            if (!it.data.text.empty()) {
                text += it.data.text;
                send({{"type", "conversation.item.input_audio_transcription.delta"}, {"item_id", item},
                      {"content_index", 0}, {"delta", it.data.text}});
            }
            if (it.done) {
                send({{"type", "conversation.item.input_audio_transcription.completed"}, {"item_id", item},
                      {"content_index", 0}, {"transcript", text}});
                break;
            }
        }
    });

    read_audio(ws, [&](std::vector<float> pcm) {
        StagePayload chunk;
        chunk.pcm = std::move(pcm);
        client.append_session(id, chunk);
    });
    client.close_session(id); // committed, or the client went away: flush what was sent
    out.join();
    ws.close();
}

// Live conversation, full duplex: the user's audio streams in, silence included, and
// the assistant's audio and text stream out frame by frame, for the whole connection.
//   client  input_audio_buffer.append, or binary PCM16; input_audio_buffer.commit ends
//           the conversation
//   server  session.created; response.created; per frame response.output_audio.delta
//           (base64 PCM16) and, when the frame has text, response.output_audio_transcript.delta;
//           at the end response.output_audio_transcript.done, response.done; error
// The conversation is one response that lasts as long as the connection.
// TODO: when the model runs slower than real time, input piles up and the delay grows
// without bound; drop audio or end the conversation past a limit.
void converse(ServedModel & m, httplib::ws::WebSocket & ws) {
    auto send = [&ws](const json & event) { ws.send(event.dump()); };
    const std::shared_ptr<void> place = admit(m, nullptr);
    if (!place) {
        send(realtime_error(busy_message(m)));
        ws.close();
        return;
    }
    Client &          client   = *m.client;
    const std::string id       = client.open_session();
    const std::string response = "resp_" + id;
    const std::string item     = "item_" + id;
    const int         rate     = int(m.model->sample_rate());
    send({{"type", "session.created"},
          {"session", {{"type", "realtime"}, {"model", m.name}, {"input_audio_format", "pcm16"},
                       {"output_audio_format", "pcm16"}, {"input_sample_rate", rate}, {"output_sample_rate", rate},
                       {"input_frame_samples", m.model->pipeline_config().stages.front().params.chunk}}}});
    send({{"type", "response.created"}, {"response", {{"id", response}, {"status", "in_progress"}}}});
    const json part = {{"response_id", response}, {"item_id", item}, {"output_index", 0}, {"content_index", 0}};

    std::atomic<bool> gone{false}; // the client left without a commit
    std::thread out([&] {
        std::string transcript;
        for (;;) {
            const StreamItem it = client.recv(id);
            if (!it.error.empty()) {
                if (!gone) {
                    send(realtime_error(it.error));
                    ws.close(); // ends the reading below: a failed conversation cannot go on
                }
                break;
            }
            if (!it.data.pcm.empty()) {
                json event = part;
                event["type"]  = "response.output_audio.delta";
                event["delta"] = encode_base64(encode_pcm16(it.data.pcm));
                send(event);
            }
            if (!it.data.text.empty()) {
                transcript += it.data.text;
                json event = part;
                event["type"]  = "response.output_audio_transcript.delta";
                event["delta"] = it.data.text;
                send(event);
            }
            if (it.done) {
                json event = part;
                event["type"]       = "response.output_audio_transcript.done";
                event["transcript"] = transcript;
                send(event);
                send({{"type", "response.done"}, {"response", {{"id", response}, {"status", "completed"}}}});
                break;
            }
        }
    });

    const bool committed = read_audio(ws, [&](std::vector<float> pcm) {
        StagePayload chunk;
        chunk.pcm = std::move(pcm);
        client.append_session(id, chunk);
    });
    // Committed: the rest of the conversation goes out. Gone: nobody listens, so the
    // request stops now and its slots free up.
    if (committed) {
        client.close_session(id);
    } else {
        gone = true;
        client.abort(id);
    }
    out.join();
    ws.close();
}

void realtime(std::vector<ServedModel> & models, const httplib::Request & req, httplib::ws::WebSocket & ws) {
    ServedModel * m = pick_realtime_model(models, req.get_param_value("model"));
    if (!m) {
        ws.send(realtime_error("no ASR or S2S model is loaded").dump());
        ws.close();
        return;
    }
    if (m->model->task() == Task::S2S) converse(*m, ws);
    else transcribe_live(*m, ws);
}

} // namespace

void create_app(httplib::Server & app, std::vector<ServedModel> & models, bool enable_metrics) {
    app.set_exception_handler([](const httplib::Request &, httplib::Response & res, std::exception_ptr ep) {
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception & e) {
            send_error(res, e.what(), 500);
        } catch (...) {
            send_error(res, "unknown error", 500);
        }
    });

    app.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        send_json(res, {{"status", "ok"}});
    });
    app.Get("/v1/models", [&models](const httplib::Request &, httplib::Response & res) {
        json data = json::array();
        for (const auto & m : models) data.push_back(model_card(m.name, *m.model));
        send_json(res, {{"object", "list"}, {"data", data}});
    });
    app.Get("/model_info", [&models](const httplib::Request &, httplib::Response & res) {
        json data = json::array();
        for (const auto & m : models) data.push_back(model_info(m.name, *m.model));
        send_json(res, {{"models", data}});
    });
    app.Post("/v1/audio/transcriptions", [&models](const httplib::Request & req, httplib::Response & res) {
        transcriptions(models, req, res);
    });
    app.Post("/v1/audio/speech", [&models](const httplib::Request & req, httplib::Response & res) {
        speech(models, req, res);
    });
    app.Get("/openapi.json", [&models, enable_metrics](const httplib::Request &, httplib::Response & res) {
        send_json(res, openapi_spec(models, enable_metrics));
    });
    app.Get("/docs", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(swagger_page(), "text/html; charset=utf-8");
    });
    app.WebSocket("/v1/realtime", [&models](const httplib::Request & req, httplib::ws::WebSocket & ws) {
        realtime(models, req, ws);
    });
    app.Get("/", [](const httplib::Request &, httplib::Response & res) {
        const std::string_view page = webui_page();
        res.set_content(page.data(), page.size(), "text/html; charset=utf-8");
    });
    if (enable_metrics) {
        app.Get("/metrics", [](const httplib::Request &, httplib::Response & res) {
            res.set_content(metrics::render(), "text/plain; version=0.0.4; charset=utf-8");
        });
    }
    // TODO: /v1/audio/speech/stream (WebSocket), /v1/audio/voices
}

} // namespace vwedjat::serve
