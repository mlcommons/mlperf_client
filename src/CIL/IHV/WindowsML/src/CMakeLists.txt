cmake_minimum_required(VERSION 3.23)
cmake_policy(SET CMP0135 NEW)

project(IHV_WindowsML VERSION 1.0)

if(NOT WIN32)
  message(FATAL_ERROR "Unsupported platform. This project requires Windows.")
endif()

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

add_compile_options(/await)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

message(STATUS "Platform: ${PLATFORM}")
message(STATUS "Architecture: ${CMAKE_SYSTEM_PROCESSOR}")

set(CMAKE_INTERMEDIATE_DIR "${CMAKE_BINARY_DIR}/Build")

if("${CMAKE_RUNTIME_OUTPUT_DIRECTORY}" STREQUAL "")
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_INTERMEDIATE_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_INTERMEDIATE_DIR}")
message(STATUS "Output directory: ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")

set(CMAKE_CONFIGURATION_TYPES "Release;Debug;RelWithDebInfo" CACHE STRING "List of build configurations" FORCE)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build, options are: Debug Release RelWithDebInfo." FORCE)
endif()

add_compile_definitions(
  $<$<CONFIG:Debug>:DEBUG_BUILD>
  $<$<CONFIG:Release>:RELEASE_BUILD>
  $<$<CONFIG:RelWithDebInfo>:RELWITHDEBINFO_BUILD>
)

set(CMAKE_INCLUDE_CURRENT_DIR ON)

if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:>DLL")
endif()

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS "*.cpp")
file(GLOB_RECURSE HEADERS CONFIGURE_DEPENDS "*.h")
# Exclude NuGet package sources/headers from being compiled
list(FILTER SOURCES EXCLUDE REGEX ".*/\\.nuget/.*")
list(FILTER HEADERS EXCLUDE REGEX ".*/\\.nuget/.*")

source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} PREFIX "Source files" FILES ${SOURCES})
source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} PREFIX "Header files" FILES ${HEADERS})

add_library(${PROJECT_NAME} SHARED ${SOURCES} ${HEADERS})

add_subdirectory(../../../../../deps/JSON JSON)
add_subdirectory(../../../../../deps/JSONSchema JSONSchema)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../common" common_cil)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../common/directml" common_directml_cil)

# Centralized version pins. Bump here, then nuke build/IHV/WindowsML to force re-install.
set(_windowsml_is_arm64 OFF)
if(CMAKE_GENERATOR_PLATFORM MATCHES "ARM64" OR
   CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|arm64|aarch64")
  set(_windowsml_is_arm64 ON)
endif()
set(MML_OGA_PACKAGE_ID "Microsoft.ML.OnnxRuntimeGenAI.WinML")
set(MML_OGA_VERSION "0.17.0")
set(MML_WINML_VERSION "2.6.74-rc")
message(STATUS
    "WindowsML packages: ${MML_OGA_PACKAGE_ID} ${MML_OGA_VERSION}, Microsoft.Windows.AI.MachineLearning ${MML_WINML_VERSION}")

set(MLPERF_OGA_NUGET_PACKAGE "$ENV{MLPERF_OGA_NUGET_PACKAGE}" CACHE FILEPATH
    "Optional local ${MML_OGA_PACKAGE_ID} .nupkg")
set(MLPERF_OGA_CUDA_NUGET_PACKAGE "$ENV{MLPERF_OGA_CUDA_NUGET_PACKAGE}" CACHE FILEPATH
    "Optional local Microsoft.ML.OnnxRuntimeGenAI.Cuda .nupkg")
set(MLPERF_WINML_NUGET_PACKAGE "$ENV{MLPERF_WINML_NUGET_PACKAGE}" CACHE FILEPATH
    "Optional local Microsoft.Windows.AI.MachineLearning .nupkg")

if(MLPERF_OGA_NUGET_PACKAGE)
  if(NOT EXISTS "${MLPERF_OGA_NUGET_PACKAGE}")
    message(FATAL_ERROR "OGA NuGet package not found: ${MLPERF_OGA_NUGET_PACKAGE}")
  endif()
  set(MML_OGA_URL "${MLPERF_OGA_NUGET_PACKAGE}")
else()
  set(MML_OGA_URL
      "https://www.nuget.org/api/v2/package/${MML_OGA_PACKAGE_ID}/${MML_OGA_VERSION}")
endif()

if(MLPERF_WINML_NUGET_PACKAGE)
  if(NOT EXISTS "${MLPERF_WINML_NUGET_PACKAGE}")
    message(FATAL_ERROR "WinML NuGet package not found: ${MLPERF_WINML_NUGET_PACKAGE}")
  endif()
  file(SHA256 "${MLPERF_WINML_NUGET_PACKAGE}" _waml_package_hash)
  set(_waml_install_id "${MML_WINML_VERSION}:${_waml_package_hash}")
else()
  set(_waml_install_id "${MML_WINML_VERSION}")
endif()

# Ensure ML package is available during configure
set(WAML_PACKAGE_ROOT   "${CMAKE_CURRENT_BINARY_DIR}/.nuget/packages/Microsoft.Windows.AI.MachineLearning")
set(WAML_VERSION_STAMP  "${WAML_PACKAGE_ROOT}/.installed-version")

# Invalidate cached install if pinned version changed since last configure
if(EXISTS "${WAML_VERSION_STAMP}")
  file(READ "${WAML_VERSION_STAMP}" _installed_version)
  string(STRIP "${_installed_version}" _installed_version)
  if(NOT "${_installed_version}" STREQUAL "${_waml_install_id}")
    message(STATUS "Microsoft.Windows.AI.MachineLearning package changed; refreshing cache...")
    file(REMOVE_RECURSE "${WAML_PACKAGE_ROOT}")
  endif()
elseif(EXISTS "${WAML_PACKAGE_ROOT}")
  file(REMOVE_RECURSE "${WAML_PACKAGE_ROOT}")
endif()

if(NOT EXISTS "${WAML_PACKAGE_ROOT}")
  if(MLPERF_WINML_NUGET_PACKAGE)
    message(STATUS "Extracting local Microsoft.Windows.AI.MachineLearning ${MML_WINML_VERSION} package...")
    file(MAKE_DIRECTORY "${WAML_PACKAGE_ROOT}")
    file(ARCHIVE_EXTRACT
         INPUT "${MLPERF_WINML_NUGET_PACKAGE}"
         DESTINATION "${WAML_PACKAGE_ROOT}")
  else()
    message(STATUS "Microsoft.Windows.AI.MachineLearning not found at ${WAML_PACKAGE_ROOT}; installing ${MML_WINML_VERSION} into build tree...")
    execute_process(
      COMMAND powershell -NoProfile -ExecutionPolicy Bypass -File "${CMAKE_CURRENT_SOURCE_DIR}/scripts/install-winml.ps1" -Version ${MML_WINML_VERSION} -OutputDir "${CMAKE_CURRENT_BINARY_DIR}/.nuget/packages"
      WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
      RESULT_VARIABLE WINML_INSTALL_RES
      OUTPUT_VARIABLE WINML_INSTALL_OUT
      ERROR_VARIABLE WINML_INSTALL_ERR
    )
    if(NOT WINML_INSTALL_RES EQUAL 0)
      message(FATAL_ERROR "Failed to install Microsoft.Windows.AI.MachineLearning (code ${WINML_INSTALL_RES}).\n${WINML_INSTALL_ERR}")
    endif()
  endif()
  file(WRITE "${WAML_VERSION_STAMP}" "${_waml_install_id}\n")
endif()
if(NOT EXISTS "${WAML_PACKAGE_ROOT}/metadata/Microsoft.Windows.AI.MachineLearning.winmd")
  message(FATAL_ERROR "Microsoft.Windows.AI.MachineLearning package has an unexpected layout")
endif()
if(MLPERF_WINML_NUGET_PACKAGE)
  file(GLOB _waml_nuspecs "${WAML_PACKAGE_ROOT}/*.nuspec")
  list(LENGTH _waml_nuspecs _waml_nuspec_count)
  if(NOT _waml_nuspec_count EQUAL 1)
    message(FATAL_ERROR "Microsoft.Windows.AI.MachineLearning package must contain exactly one .nuspec file")
  endif()
  list(GET _waml_nuspecs 0 _waml_nuspec)
  file(READ "${_waml_nuspec}" _waml_nuspec_content)
  string(FIND "${_waml_nuspec_content}"
      "<id>Microsoft.Windows.AI.MachineLearning</id>" _waml_id_index)
  string(FIND "${_waml_nuspec_content}"
      "<version>${MML_WINML_VERSION}</version>" _waml_version_index)
  if(_waml_id_index EQUAL -1 OR _waml_version_index EQUAL -1)
    message(FATAL_ERROR
        "The local WinML package must be Microsoft.Windows.AI.MachineLearning ${MML_WINML_VERSION}")
  endif()
endif()

# Resolve Windows SDK Union Metadata (Windows.winmd) from installed Windows SDK
set(WINSDK_DIR "$ENV{WindowsSdkDir}")
set(WINSDK_VER "$ENV{WindowsSDKVersion}")
if(WINSDK_DIR STREQUAL "")
  set(WINSDK_DIR "C:/Program Files (x86)/Windows Kits/10")
endif()
if(NOT WINSDK_VER STREQUAL "")
  string(REGEX REPLACE "\\\\$" "" WINSDK_VER "${WINSDK_VER}")
  set(WSDK_UNION_METADATA_DIR "${WINSDK_DIR}/UnionMetadata/${WINSDK_VER}")
else()
  # Only consider versioned folders (exclude 'Facade')
  file(GLOB WINSDK_UM_DIRS "${WINSDK_DIR}/UnionMetadata/[0-9]*")
  if(NOT WINSDK_UM_DIRS)
    message(FATAL_ERROR "Windows SDK UnionMetadata not found under ${WINSDK_DIR}. Install Windows 10/11 SDK.")
  endif()
  list(SORT WINSDK_UM_DIRS)
  list(REVERSE WINSDK_UM_DIRS)
  list(GET WINSDK_UM_DIRS 0 WSDK_UNION_METADATA_DIR)
endif()
set(WINDOWS_WINMD "${WSDK_UNION_METADATA_DIR}/Windows.winmd")
if(NOT EXISTS "${WINDOWS_WINMD}")
  message(FATAL_ERROR "Windows.winmd not found in ${WSDK_UNION_METADATA_DIR}. Ensure Windows SDK is installed.")
endif()
set(WINDOWS_FACADE_WINMD "${WSDK_UNION_METADATA_DIR}/Facade/windows.winmd")
set(CPPWINRT_REF_ARGS -reference "${WINDOWS_WINMD}")
if(EXISTS "${WINDOWS_FACADE_WINMD}")
  list(APPEND CPPWINRT_REF_ARGS -reference "${WINDOWS_FACADE_WINMD}")
endif()

set(WAML_METADATA_DIR "${WAML_PACKAGE_ROOT}/metadata")

include(FetchContent)

if(MLPERF_OGA_NUGET_PACKAGE)
  set(OGA_ROOT "${CMAKE_CURRENT_BINARY_DIR}/.nuget/packages/${MML_OGA_PACKAGE_ID}")
  set(OGA_VERSION_STAMP "${OGA_ROOT}/.installed-package")
  file(SHA256 "${MLPERF_OGA_NUGET_PACKAGE}" _oga_package_hash)
  set(_oga_install_id "${MML_OGA_PACKAGE_ID}:${MML_OGA_VERSION}:${_oga_package_hash}")
  if(EXISTS "${OGA_VERSION_STAMP}")
    file(READ "${OGA_VERSION_STAMP}" _installed_oga)
    string(STRIP "${_installed_oga}" _installed_oga)
    if(NOT "${_installed_oga}" STREQUAL "${_oga_install_id}")
      file(REMOVE_RECURSE "${OGA_ROOT}")
    endif()
  elseif(EXISTS "${OGA_ROOT}")
    file(REMOVE_RECURSE "${OGA_ROOT}")
  endif()
  if(NOT EXISTS "${OGA_ROOT}")
    message(STATUS "Extracting local ${MML_OGA_PACKAGE_ID} ${MML_OGA_VERSION} package...")
    file(MAKE_DIRECTORY "${OGA_ROOT}")
    file(ARCHIVE_EXTRACT
         INPUT "${MLPERF_OGA_NUGET_PACKAGE}"
         DESTINATION "${OGA_ROOT}")
    file(WRITE "${OGA_VERSION_STAMP}" "${_oga_install_id}\n")
  endif()
  if(NOT EXISTS "${OGA_ROOT}/build/native/include/ort_genai.h")
    message(FATAL_ERROR "${MML_OGA_PACKAGE_ID} package has an unexpected layout")
  endif()
  file(GLOB _oga_nuspecs "${OGA_ROOT}/*.nuspec")
  list(LENGTH _oga_nuspecs _oga_nuspec_count)
  if(NOT _oga_nuspec_count EQUAL 1)
    message(FATAL_ERROR "${MML_OGA_PACKAGE_ID} package must contain exactly one .nuspec file")
  endif()
  list(GET _oga_nuspecs 0 _oga_nuspec)
  file(READ "${_oga_nuspec}" _oga_nuspec_content)
  string(FIND "${_oga_nuspec_content}" "<id>${MML_OGA_PACKAGE_ID}</id>" _oga_id_index)
  string(FIND "${_oga_nuspec_content}" "<version>${MML_OGA_VERSION}</version>" _oga_version_index)
  if(_oga_id_index EQUAL -1 OR _oga_version_index EQUAL -1)
    message(FATAL_ERROR
        "The local OGA package must be ${MML_OGA_PACKAGE_ID} ${MML_OGA_VERSION}")
  endif()
else()
  FetchContent_Declare(
    OGA
    URL ${MML_OGA_URL}
  )
  FetchContent_MakeAvailable(OGA)
  set(OGA_ROOT "${oga_SOURCE_DIR}")
endif()

set(_oga_cuda_runtime_id "win-x64")
if(_windowsml_is_arm64)
  set(_oga_cuda_runtime_id "win-arm64")
endif()

set(OGA_CUDA_DLL
    "${OGA_ROOT}/runtimes/${_oga_cuda_runtime_id}/native/onnxruntime-genai-cuda.dll")
if(MLPERF_OGA_CUDA_NUGET_PACKAGE)
  if(NOT EXISTS "${MLPERF_OGA_CUDA_NUGET_PACKAGE}")
    message(FATAL_ERROR "OGA CUDA NuGet package not found: ${MLPERF_OGA_CUDA_NUGET_PACKAGE}")
  endif()
  set(OGA_CUDA_ROOT "${CMAKE_CURRENT_BINARY_DIR}/.nuget/packages/Microsoft.ML.OnnxRuntimeGenAI.Cuda")
  set(OGA_CUDA_VERSION_STAMP "${OGA_CUDA_ROOT}/.installed-package")
  file(SHA256 "${MLPERF_OGA_CUDA_NUGET_PACKAGE}" _oga_cuda_package_hash)
  set(_oga_cuda_install_id "${MML_OGA_VERSION}:${_oga_cuda_package_hash}")
  if(EXISTS "${OGA_CUDA_VERSION_STAMP}")
    file(READ "${OGA_CUDA_VERSION_STAMP}" _installed_oga_cuda)
    string(STRIP "${_installed_oga_cuda}" _installed_oga_cuda)
  endif()
  if(NOT "${_installed_oga_cuda}" STREQUAL "${_oga_cuda_install_id}")
    file(REMOVE_RECURSE "${OGA_CUDA_ROOT}")
  endif()
  if(NOT EXISTS "${OGA_CUDA_ROOT}")
    message(STATUS "Extracting local Microsoft.ML.OnnxRuntimeGenAI.Cuda ${MML_OGA_VERSION} package...")
    file(MAKE_DIRECTORY "${OGA_CUDA_ROOT}")
    file(ARCHIVE_EXTRACT
         INPUT "${MLPERF_OGA_CUDA_NUGET_PACKAGE}"
         DESTINATION "${OGA_CUDA_ROOT}")
    file(WRITE "${OGA_CUDA_VERSION_STAMP}" "${_oga_cuda_install_id}\n")
  endif()
  set(OGA_CUDA_DLL
      "${OGA_CUDA_ROOT}/runtimes/${_oga_cuda_runtime_id}/native/onnxruntime-genai-cuda.dll")
endif()
if(NOT EXISTS "${OGA_CUDA_DLL}")
  message(FATAL_ERROR
      "${MML_OGA_PACKAGE_ID} ${MML_OGA_VERSION} has no ${_oga_cuda_runtime_id} CUDA sidecar")
endif()

# Generate C++/WinRT projection headers before build
find_program(CPPWINRT_EXECUTABLE NAMES cppwinrt)
if(NOT CPPWINRT_EXECUTABLE)
  message(FATAL_ERROR "cppwinrt tool not found in PATH. Install C++/WinRT tooling (Windows SDK/VS) so 'cppwinrt' is available.")
endif()

add_custom_target(generate_winml_projection
    COMMAND ${CPPWINRT_EXECUTABLE}
      -verbose
      -in "${WSDK_UNION_METADATA_DIR}"
      -in "${WAML_METADATA_DIR}"
      ${CPPWINRT_REF_ARGS}
      -out "${WAML_METADATA_DIR}"
    DEPENDS "${WAML_METADATA_DIR}/Microsoft.Windows.AI.MachineLearning.winmd"
    COMMENT "Generating C++/WinRT projection headers for Microsoft.Windows.AI.MachineLearning"
)
add_dependencies(${PROJECT_NAME} generate_winml_projection)

if(NOT _windowsml_is_arm64)
  set(OGA_LIB_DIR "${OGA_ROOT}/runtimes/win-x64/native")
  # 2.0.300 layout: .lib files live in lib/native/<arch>, .dll files in runtimes/win-<arch>/native
  set(WAML_LIB_DIR "${WAML_PACKAGE_ROOT}/lib/native/x64")
  set(WAML_DLL_DIR "${WAML_PACKAGE_ROOT}/runtimes/win-x64/native")
else()
  set(OGA_LIB_DIR "${OGA_ROOT}/runtimes/win-arm64/native")
  set(WAML_LIB_DIR "${WAML_PACKAGE_ROOT}/lib/native/arm64")
  set(WAML_DLL_DIR "${WAML_PACKAGE_ROOT}/runtimes/win-arm64/native")
endif()

set(OGA_INCLUDE_DIR "${OGA_ROOT}/build/native/include")
set(WAML_INCLUDE_DIR "${WAML_PACKAGE_ROOT}/include")

file(GLOB OGA_LIBS "${OGA_LIB_DIR}/*.lib")
file(GLOB OGA_DLLS "${OGA_LIB_DIR}/*.dll")
list(FILTER OGA_LIBS EXCLUDE REGEX "onnxruntime-genai-cuda\\.lib$")
list(FILTER OGA_DLLS EXCLUDE REGEX "onnxruntime-genai-cuda\\.dll$")
file(GLOB WAML_LIBS "${WAML_LIB_DIR}/*.lib")
file(GLOB WAML_DLLS "${WAML_DLL_DIR}/*.dll")

if(NOT OGA_LIBS OR NOT OGA_DLLS)
  message(FATAL_ERROR
      "${MML_OGA_PACKAGE_ID} ${MML_OGA_VERSION} has no native libraries for this architecture")
endif()
if(NOT WAML_LIBS OR NOT WAML_DLLS)
  message(FATAL_ERROR
      "Microsoft.Windows.AI.MachineLearning ${MML_WINML_VERSION} has no native libraries for this architecture")
endif()

target_include_directories(${PROJECT_NAME}
    PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../common"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../.."
    "${OGA_INCLUDE_DIR}"
    "${WAML_INCLUDE_DIR}"
    "${WAML_METADATA_DIR}"
)

set_target_properties(${PROJECT_NAME} PROPERTIES CXX_CLANG_TIDY "${CLANG_TIDY_COMMAND}")

target_link_libraries(${PROJECT_NAME}
    PRIVATE
    nlohmann_json::nlohmann_json
    nlohmann_json_schema_validator::validator
    common_cil
    common_directml_cil
    ${OGA_LIBS}
    ${WAML_LIBS}
    d3d12
    dxgi
    d3dcompiler
)

# `onnxruntime-genai-cuda.dll` goes into a `tensorrtrtx/` subfolder so the
# loader can't find it unless the IHV explicitly adds that subfolder for
# NvTensorRtRtx scenarios. See base_inference.cpp for the rationale.
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E rm -f
      "$<TARGET_FILE_DIR:${PROJECT_NAME}>/onnxruntime-genai-cuda.dll"
)
foreach(_oga_dll IN LISTS OGA_DLLS)
  add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${_oga_dll}"
          "$<TARGET_FILE_DIR:${PROJECT_NAME}>"
  )
endforeach()

if(OGA_CUDA_DLL)
  add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/tensorrtrtx"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${OGA_CUDA_DLL}"
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/tensorrtrtx/"
  )
else()
  add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E rm -f
        "$<TARGET_FILE_DIR:${PROJECT_NAME}>/tensorrtrtx/onnxruntime-genai-cuda.dll"
  )
endif()

if(WAML_DLLS)
  add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${WAML_DLLS}
        $<TARGET_FILE_DIR:${PROJECT_NAME}>
  )
endif()

# Link necessary WinRT libraries
target_link_libraries(${PROJECT_NAME} PRIVATE
    windowsapp
    runtimeobject
)

option(MLPERF_WINDOWSML_BUILD_TESTS "Build WindowsML image pipeline tests" OFF)
if(MLPERF_WINDOWSML_BUILD_TESTS)
  enable_testing()
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../../../tests/WindowsML" image_tests)
endif()
