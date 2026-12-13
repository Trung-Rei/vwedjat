add_library(vwedjat STATIC
    core/backend.cpp
    core/graph.cpp
    core/metrics.cpp
    core/model_loader.cpp
    core/gguf_loader.cpp
    core/safetensors_loader.cpp

    scheduling/scheduler.cpp
    scheduling/simple_scheduler.cpp
    scheduling/session_scheduler.cpp
    scheduling/omni_scheduler.cpp
    scheduling/streaming_vocoder_scheduler.cpp

    pipeline/stage_payload.cpp
    pipeline/stage.cpp
    pipeline/coordinator.cpp
    pipeline/runner.cpp
    pipeline/client.cpp

    models/registry.cpp
    models/nemotron_3_5_asr_streaming/nemotron_3_5_asr_streaming.cpp
    models/nemotron_3_5_asr_streaming/features.cpp
    models/nemotron_3_5_asr_streaming/encoder.cpp
    models/nemotron_3_5_asr_streaming/decoder.cpp

    models/fun_cosyvoice3_tts_streaming/fun_cosyvoice3_tts_streaming.cpp
    models/fun_cosyvoice3_tts_streaming/frontend.cpp
    models/fun_cosyvoice3_tts_streaming/llm.cpp
    models/fun_cosyvoice3_tts_streaming/flow.cpp
    models/fun_cosyvoice3_tts_streaming/hift.cpp
)
add_library(vwedjat::vwedjat ALIAS vwedjat)

find_package(Threads REQUIRED)
target_include_directories(vwedjat
    PUBLIC  ${PROJECT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vwedjat
    PUBLIC  ggml Threads::Threads
    PRIVATE nlohmann_json::nlohmann_json)

if (NOT MSVC)
    target_compile_options(vwedjat PRIVATE -Wall -Wextra -Wpedantic)
endif()

# OpenAI-compatible server (vwedjat serve), separate so the core library has no HTTP dependency
if (VWEDJAT_BUILD_SERVER)
    add_library(vwedjat_serve STATIC
        serve/launcher.cpp
        serve/openai_api.cpp
        serve/openapi.cpp
        serve/protocol.cpp
        serve/audio.cpp
    )
    target_include_directories(vwedjat_serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(vwedjat_serve
        PUBLIC  vwedjat
        PRIVATE httplib::httplib nlohmann_json::nlohmann_json)
    if (NOT MSVC)
        target_compile_options(vwedjat_serve PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()
