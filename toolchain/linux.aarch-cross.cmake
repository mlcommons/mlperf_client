set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
# SYSTEM_NAME == host (Linux), so CMake doesn't auto-flag this as a cross build;
# force it so find_package cross logic (e.g. FindCUDAToolkit's sbsa-linux target
# resolution) engages instead of picking host x86_64 libs.
set(CMAKE_CROSSCOMPILING TRUE)

set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)

# CUDA aarch64 cross: FindCUDAToolkit otherwise defaults to the host x86_64
# target tree (CMake issue #24192). Pin the sbsa target so cudart/cublas resolve
# to the aarch64 libs/stubs. Override with -DCUDAToolkit_TARGET_DIR=... if your
# toolkit lives elsewhere.
if(NOT DEFINED CUDAToolkit_ROOT)
    set(CUDAToolkit_ROOT "/usr/local/cuda")
endif()
if(NOT DEFINED CUDAToolkit_TARGET_DIR AND EXISTS "${CUDAToolkit_ROOT}/targets/sbsa-linux")
    set(CUDAToolkit_TARGET_DIR "${CUDAToolkit_ROOT}/targets/sbsa-linux")
endif()
