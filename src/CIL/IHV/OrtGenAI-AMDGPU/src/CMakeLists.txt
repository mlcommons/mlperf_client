add_library(IHV_OrtGenAI_amdgpu SHARED
    llm_inference.cpp
    ort_genai_amdgpu.cpp
)

target_include_directories(IHV_OrtGenAI_amdgpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../common"
    "${CMAKE_CURRENT_SOURCE_DIR}/../.."
    "${CMAKE_SOURCE_DIR}/deps/JSON/include"
    "${ORT_GENAI_INSTALL_DIR}/include"
)

target_link_libraries(IHV_OrtGenAI_amdgpu PRIVATE
    "${ORT_GENAI_INSTALL_DIR}/lib/onnxruntime-genai.lib"
)

target_compile_features(IHV_OrtGenAI_amdgpu PRIVATE cxx_std_20)
target_compile_definitions(IHV_OrtGenAI_amdgpu PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
)

set_target_properties(IHV_OrtGenAI_amdgpu PROPERTIES
    OUTPUT_NAME "IHV_OrtGenAI_amdgpu"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/IHV/OrtGenAI-AMDGPU/bin"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/IHV/OrtGenAI-AMDGPU/bin"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/IHV/OrtGenAI-AMDGPU/lib"
)

foreach(_config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(IHV_OrtGenAI_amdgpu PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_${_config} "${CMAKE_BINARY_DIR}/IHV/OrtGenAI-AMDGPU/bin/$<CONFIG>"
        LIBRARY_OUTPUT_DIRECTORY_${_config} "${CMAKE_BINARY_DIR}/IHV/OrtGenAI-AMDGPU/bin/$<CONFIG>"
        ARCHIVE_OUTPUT_DIRECTORY_${_config} "${CMAKE_BINARY_DIR}/IHV/OrtGenAI-AMDGPU/lib/$<CONFIG>"
    )
endforeach()
