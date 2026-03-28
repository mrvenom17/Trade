cmake_minimum_required(VERSION 3.16)

# ─────────────────────────────────────────────────────────────────────────────
# Project
# ─────────────────────────────────────────────────────────────────────────────
project(chaos_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Silence legacy FindBoost usage completely
cmake_policy(SET CMP0167 NEW)

# ─────────────────────────────────────────────────────────────────────────────
# FlatBuffers Code Generation
# ─────────────────────────────────────────────────────────────────────────────
find_program(FLATC_EXECUTABLE
    NAMES flatc
    HINTS /opt/homebrew/bin /usr/local/bin
    REQUIRED
)

set(SCHEMA_FILE ${CMAKE_SOURCE_DIR}/../schema/msle.fbs)
set(GENERATED_DIR ${CMAKE_BINARY_DIR}/generated)

file(MAKE_DIRECTORY ${GENERATED_DIR})

add_custom_command(
    OUTPUT ${GENERATED_DIR}/schema_generated.h
    COMMAND ${FLATC_EXECUTABLE} --cpp -o ${GENERATED_DIR} ${SCHEMA_FILE}
    DEPENDS ${SCHEMA_FILE}
    COMMENT "Generating FlatBuffers C++ schema"
)

add_custom_target(flatbuffers_gen DEPENDS ${GENERATED_DIR}/schema_generated.h)

# ─────────────────────────────────────────────────────────────────────────────
# Dependencies
# ─────────────────────────────────────────────────────────────────────────────

# pkg-config
find_package(PkgConfig REQUIRED)

# ZeroMQ (libzmq)
pkg_check_modules(ZMQ REQUIRED IMPORTED_TARGET libzmq)

# OpenSSL
find_package(OpenSSL REQUIRED)

# Boost (HEADER-ONLY: Asio / Beast / System)
find_path(BOOST_INCLUDE_DIR
    NAMES boost/asio.hpp
    HINTS /opt/homebrew/include /usr/local/include /usr/include
    REQUIRED
)

# RapidJSON (header-only)
find_path(RAPIDJSON_INCLUDE_DIR
    NAMES rapidjson/document.h
    HINTS /opt/homebrew/include /usr/local/include /usr/include
)

# Simdjson
find_path(SIMDJSON_INCLUDE_DIR
    NAMES simdjson.h
    HINTS /opt/homebrew/include /usr/local/include /usr/include
)
find_library(SIMDJSON_LIBRARY
    NAMES simdjson
    HINTS /opt/homebrew/lib /usr/local/lib /usr/lib
)

# FlatBuffers headers (runtime)
find_path(FLATBUFFERS_INCLUDE_DIR
    NAMES flatbuffers/flatbuffers.h
    HINTS /opt/homebrew/include /usr/local/include /usr/include
)

# cppzmq (header-only C++ wrapper)
find_path(CPPZMQ_INCLUDE_DIR
    NAMES zmq.hpp
    HINTS /opt/homebrew/include /usr/local/include /usr/include
)

# ─────────────────────────────────────────────────────────────────────────────
# Build Target
# ─────────────────────────────────────────────────────────────────────────────
add_executable(chaos_engine
    main.cpp
)

add_dependencies(chaos_engine flatbuffers_gen)

target_include_directories(chaos_engine PRIVATE
    ${GENERATED_DIR}
    ${BOOST_INCLUDE_DIR}
    ${RAPIDJSON_INCLUDE_DIR}
    ${SIMDJSON_INCLUDE_DIR}
    ${FLATBUFFERS_INCLUDE_DIR}
    ${CPPZMQ_INCLUDE_DIR}
)

target_link_libraries(chaos_engine PRIVATE
    PkgConfig::ZMQ
    OpenSSL::SSL
    OpenSSL::Crypto
    ${SIMDJSON_LIBRARY}
)

# libcurl for async REST execution (Day 3)
find_package(CURL REQUIRED)
target_link_libraries(chaos_engine PRIVATE CURL::libcurl)

# ─────────────────────────────────────────────────────────────────────────────
# Compile Definitions & Day 5 Optimization Flags
# ─────────────────────────────────────────────────────────────────────────────
target_compile_definitions(chaos_engine PRIVATE
    BOOST_ASIO_NO_DEPRECATED
    BOOST_BEAST_USE_STD_STRING_VIEW
)

# Day 5: Aggressive optimization for cache locality + SIMD
target_compile_options(chaos_engine PRIVATE -O3 -march=native -funroll-loops)

# ─────────────────────────────────────────────────────────────────────────────
# Day 6: sim_feeder
# ─────────────────────────────────────────────────────────────────────────────
add_executable(sim_feeder sim_feeder.cpp)

target_include_directories(sim_feeder PRIVATE
    ${CPPZMQ_INCLUDE_DIR}
)

target_link_libraries(sim_feeder PRIVATE PkgConfig::ZMQ)
target_compile_definitions(sim_feeder PRIVATE
    BOOST_ASIO_NO_DEPRECATED
    BOOST_BEAST_USE_STD_STRING_VIEW
)
target_compile_options(sim_feeder PRIVATE -O3 -march=native -funroll-loops)