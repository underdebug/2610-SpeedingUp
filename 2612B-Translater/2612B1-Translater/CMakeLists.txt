cmake_minimum_required(VERSION 3.21)
project(AudioTranslator LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(SHERPA_ONNX_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../3rdparty/sherpa-onnx"
    CACHE PATH "Path to a sherpa-onnx source checkout")
set(sherpa_source "${SHERPA_ONNX_SOURCE_DIR}")
if(NOT EXISTS "${sherpa_source}/sherpa-onnx/c-api/c-api.h"
   AND sherpa_source STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/../../../3rdparty/sherpa-onnx"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../3rdParty/sherpa-onnx/sherpa-onnx/c-api/c-api.h")
    set(sherpa_source "${CMAKE_CURRENT_SOURCE_DIR}/../../../3rdParty/sherpa-onnx")
endif()
if(NOT EXISTS "${sherpa_source}/sherpa-onnx/c-api/c-api.h")
    message(FATAL_ERROR "Set SHERPA_ONNX_SOURCE_DIR to your sherpa-onnx checkout (currently: ${sherpa_source})")
endif()
message(STATUS "Using sherpa-onnx from ${sherpa_source}")

# The static ONNX Runtime package can crash during device discovery on Linux.
option(BUILD_SHARED_LIBS "Build sherpa-onnx with shared libraries" ON)
set(SHERPA_ONNX_ENABLE_C_API ON)
set(SHERPA_ONNX_ENABLE_BINARY OFF)
set(SHERPA_ONNX_BUILD_C_API_EXAMPLES OFF)
set(SHERPA_ONNX_ENABLE_PORTAUDIO OFF)
set(SHERPA_ONNX_ENABLE_WEBSOCKET OFF)
set(SHERPA_ONNX_ENABLE_TTS OFF)
set(SHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION OFF)
set(SHERPA_ONNX_LINK_LIBSTDCPP_STATICALLY OFF)
set(SHERPA_ONNX_USE_STATIC_CRT OFF)
add_subdirectory("${sherpa_source}" sherpa-onnx EXCLUDE_FROM_ALL)

find_package(Qt6 6.5 REQUIRED COMPONENTS Quick QuickControls2 Multimedia Concurrent)
qt_standard_project_setup(REQUIRES 6.5)
qt_add_executable(audio-translator main.cpp Translator.cpp Translator.h)
qt_add_qml_module(audio-translator URI AudioTranslator QML_FILES Main.qml)
target_link_libraries(audio-translator PRIVATE Qt6::Quick Qt6::QuickControls2
    Qt6::Multimedia Qt6::Concurrent sherpa-onnx-c-api)
