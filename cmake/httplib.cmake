# cpp-httplib (header-only HTTP server, the one llama-server uses), for tools/server.
# Uses an installed copy when there is one, otherwise fetches the release archive.
# The server has no TLS or compression: put a reverse proxy in front for HTTPS. Model
# downloads from Hugging Face use HTTPS through OpenSSL when it is found (src/CMakeLists.txt).

find_package(httplib 0.70 QUIET)

if (TARGET httplib::httplib)
    return()
endif()

include(FetchContent)
FetchContent_Declare(httplib
    URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.70.0.tar.gz
    URL_HASH SHA256=8692d235059c79e96967688f172e9db0ae3a3aebceeeadbe8606f28418775a48
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE # extraction time: a new version rebuilds what includes it
    SOURCE_SUBDIR do-not-add) # only the header; skip its CMakeLists
FetchContent_MakeAvailable(httplib)

find_package(Threads REQUIRED)
add_library(httplib INTERFACE)
add_library(httplib::httplib ALIAS httplib)
target_include_directories(httplib SYSTEM INTERFACE "${httplib_SOURCE_DIR}")
target_link_libraries(httplib INTERFACE Threads::Threads)
if (WIN32)
    target_link_libraries(httplib INTERFACE ws2_32)
endif()
