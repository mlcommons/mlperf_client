cmake_minimum_required(VERSION 3.20)
project(IHV_CUDAXceed VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CX_IHV_USE_CUDA_RUNTIME "Link cudart for GPU Compute Capability probing" OFF)
option(CX_IHV_BUILD_TESTS "Build dynamic-loader C ABI self-test harness" OFF)

# Locate mlperf_client IHV.h (works both inside mlperf_client and standalone)
if(NOT DEFINED MLPERF_CLIENT_ROOT)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../IHV.h")
    get_filename_component(MLPERF_CLIENT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
  else()
    set(MLPERF_CLIENT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../mlperf_client-main" CACHE PATH "Path to mlperf_client repo")
  endif()
endif()

set(CX_IHV_HEADER_DIR "${MLPERF_CLIENT_ROOT}/src/CIL/IHV")
if(NOT EXISTS "${CX_IHV_HEADER_DIR}/IHV.h")
  message(FATAL_ERROR "IHV.h not found at ${CX_IHV_HEADER_DIR}/IHV.h; pass -DMLPERF_CLIENT_ROOT=<path>")
endif()

add_library(ihv_cudaxceed SHARED
  cudaxceed_ihv_handler.cpp
)
set_target_properties(ihv_cudaxceed PROPERTIES
  OUTPUT_NAME "IHV_CUDAXceed"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin/$<CONFIG>"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin/$<CONFIG>"
)

target_include_directories(ihv_cudaxceed SYSTEM PRIVATE "${CX_IHV_HEADER_DIR}")

# Portable nlohmann/json.hpp discovery: target -> mlperf_client deps -> user include dir -> find_package
set(NLOHMANN_JSON_INCLUDE_DIR "" CACHE PATH "Optional directory containing nlohmann/json.hpp")
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(ihv_cudaxceed PRIVATE nlohmann_json::nlohmann_json)
elseif(EXISTS "${MLPERF_CLIENT_ROOT}/deps/JSON/single_include/nlohmann/json.hpp")
  target_include_directories(ihv_cudaxceed SYSTEM PRIVATE "${MLPERF_CLIENT_ROOT}/deps/JSON/single_include")
elseif(NLOHMANN_JSON_INCLUDE_DIR AND EXISTS "${NLOHMANN_JSON_INCLUDE_DIR}/nlohmann/json.hpp")
  target_include_directories(ihv_cudaxceed SYSTEM PRIVATE "${NLOHMANN_JSON_INCLUDE_DIR}")
else()
  find_package(nlohmann_json REQUIRED)
  target_link_libraries(ihv_cudaxceed PRIVATE nlohmann_json::nlohmann_json)
endif()

if(MSVC)
  target_compile_options(ihv_cudaxceed PRIVATE /W4 /WX /wd4200 /permissive- /utf-8 /EHsc)
  target_compile_definitions(ihv_cudaxceed PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(ihv_cudaxceed PRIVATE -Wall -Wextra -Werror -Wno-unused-parameter)
endif()

if(CX_IHV_USE_CUDA_RUNTIME)
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(ihv_cudaxceed PRIVATE CX_IHV_USE_CUDA_RUNTIME=1)
  target_link_libraries(ihv_cudaxceed PRIVATE CUDA::cudart)
endif()

if(WIN32)
  target_link_libraries(ihv_cudaxceed PRIVATE ws2_32)
else()
  target_link_libraries(ihv_cudaxceed PRIVATE pthread)
endif()

install(TARGETS ihv_cudaxceed
  RUNTIME DESTINATION .
  LIBRARY DESTINATION .
)

if(CX_IHV_BUILD_TESTS)
  add_executable(test_ihv_cudaxceed_loader test_ihv_loader.cpp)
  target_include_directories(test_ihv_cudaxceed_loader SYSTEM PRIVATE "${CX_IHV_HEADER_DIR}")
  if(MSVC)
    target_compile_options(test_ihv_cudaxceed_loader PRIVATE /W4 /WX /wd4200 /permissive- /utf-8 /EHsc)
  else()
    target_compile_options(test_ihv_cudaxceed_loader PRIVATE -Wall -Wextra -Werror -Wno-unused-parameter)
    target_link_libraries(test_ihv_cudaxceed_loader PRIVATE ${CMAKE_DL_LIBS})
  endif()
endif()
