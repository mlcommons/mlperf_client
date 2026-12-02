cmake_minimum_required(VERSION 3.15)
cmake_policy(SET CMP0135 NEW)

if(NOT WIN32 OR CMAKE_SIZEOF_VOID_P EQUAL 4)
    message(FATAL_ERROR "OrtGenAI-AMDGPU is supported only on 64-bit Windows")
endif()

# Reuse the SDK already fetched for OrtGenAI-RyzenAI. A standalone AMDGPU
# build downloads the same ONNX Runtime GenAI C API package.
set(_ort_genai_sdk "${CMAKE_BINARY_DIR}/_deps/oga_ryzenai-src")
if(NOT EXISTS "${_ort_genai_sdk}/include/ort_genai_c.h" OR
   NOT EXISTS "${_ort_genai_sdk}/lib/onnxruntime-genai.lib")
    include(FetchContent)
    FetchContent_Declare(
        oga_amdgpu
        URL https://client.mlcommons-storage.org/deps/2.5/binaries/OrtGenAI/0.14.0/onnxruntime-genai-0.14.0-win-x64.zip
        URL_HASH SHA256=8a303e52dc7be8fb2a5331929af451a25ac59774102d7fd09ef673adc85c5ebf
    )
    FetchContent_MakeAvailable(oga_amdgpu)
    set(_ort_genai_sdk "${oga_amdgpu_SOURCE_DIR}")
endif()

set(ORT_GENAI_INSTALL_DIR "${_ort_genai_sdk}")
message(STATUS "OrtGenAI-AMDGPU uses ONNX Runtime GenAI at ${ORT_GENAI_INSTALL_DIR}")

add_subdirectory(src)
