# cpp-httplib (header-only HTTP server, the one llama-server uses), for tools/server.
# Uses an installed copy when there is one, otherwise fetches the release archive.
# The server has no TLS or compression: put a reverse proxy in front for HTTPS. Model
# downloads from Hugging Face use HTTPS through OpenSSL 3 when it is found.

find_package(httplib 0.70 QUIET)

if (NOT TARGET httplib::httplib)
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
endif()

# HTTPS, for --model user/name. Set on httplib itself: every file that includes
# httplib.h must see the same CPPHTTPLIB_OPENSSL_SUPPORT, or the objects disagree on
# the layout of its classes.
set(VWEDJAT_HAS_HF OFF)
if (VWEDJAT_HF_DOWNLOAD)
    if (APPLE AND NOT OPENSSL_ROOT_DIR)
        foreach (prefix /opt/homebrew/opt/openssl@3 /usr/local/opt/openssl@3)
            if (EXISTS "${prefix}")
                set(OPENSSL_ROOT_DIR "${prefix}")
                break()
            endif()
        endforeach()
    endif()
    find_package(OpenSSL 3 QUIET)
endif()
if (OpenSSL_FOUND)
    get_target_property(httplib_target httplib::httplib ALIASED_TARGET)
    if (NOT httplib_target)
        set(httplib_target httplib::httplib) # an installed copy
    endif()
    set_property(TARGET ${httplib_target} APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS CPPHTTPLIB_OPENSSL_SUPPORT)
    set_property(TARGET ${httplib_target} APPEND PROPERTY INTERFACE_LINK_LIBRARIES OpenSSL::SSL OpenSSL::Crypto)
    if (APPLE) # httplib reads the CA certificates from the keychain
        set_property(TARGET ${httplib_target} APPEND PROPERTY INTERFACE_LINK_LIBRARIES
                     "-framework CoreFoundation" "-framework Security")
    endif()
    set(VWEDJAT_HAS_HF ON)
    message(STATUS "vwedjat: Hugging Face downloads (OpenSSL ${OPENSSL_VERSION})")
else()
    message(STATUS "vwedjat: no OpenSSL 3, --model takes local paths only")
endif()
