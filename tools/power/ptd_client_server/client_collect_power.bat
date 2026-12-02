@echo off
setlocal enabledelayedexpansion

:: if using AMR: 143.183.33.10 corp.intel.com
set SERVER_IP=192.168.1.5
set NTP_SERVER=time.google.com
set OUTDIR=OUTDIR
set CMD_BASELINE=C:\work\mlperf-power\runners\run-mlperf
set FOLDER_EXECUTABLE=C:\work\mlperf-client-1.0.0\
set LOADGEN_OTHER_FILES=debug.log results.json


set CONFIG_LIST=Qwen3_NVIDIA_llamacpp-CUDA_GPU_test

::INTEL
::Qwen3_Intel_NativeOpenVINO_GPU_Default ^
::Phi4mini_Intel_NativeOpenVINO_GPU_Default ^
::Llama3.1_Intel_NativeOpenVINO_GPU_Default ^
::Qwen3_Intel_NativeOpenVINO_NPU_Default ^
::Phi4mini_Intel_NativeOpenVINO_NPU_Default ^
::Llama3.1_Intel_NativeOpenVINO_NPU_Default

::AMD
::Qwen3_AMD_OrtGenAI-RyzenAI_NPU-GPU ^
::Phi4mini_AMD_OrtGenAI-RyzenAI_NPU-GPU ^
::Llama3.1_AMD_OrtGenAI-RyzenAI_NPU-GPU

::NVIDIA
::Qwen3_NVIDIA_llamacpp-CUDA_GPU ^
::Phi4mini_NVIDIA_llamacpp-CUDA_GPU ^
::Llama3.1_NVIDIA_llamacpp-CUDA_GPU

::Qualcomm
::Phi4mini_Qualcomm_NativeQNN_NPU ^
::Llama3.1_Qualcomm_NativeQNN_NPU

for %%c in (%CONFIG_LIST%) do (
    echo ============================
    echo Processing %%c
    
    echo %%c | findstr /i "qwen3" >nul
    if !errorlevel! == 0 (
        set "LOADGEN_LOG_FILE=qwen3_executor.log"
    ) else (
        echo %%c | findstr /i "llama3" >nul
        if !errorlevel! == 0 (
            set "LOADGEN_LOG_FILE=llama3_executor.log"
        ) else (
            echo %%c | findstr /i "phi4mini" >nul
            if !errorlevel! == 0 (
                set "LOADGEN_LOG_FILE=phi4mini_executor.log"
            )
        )
    )

    set "LABEL=%%c"
    set "CMD=%CMD_BASELINE%_%%c.bat"
    set "OUT_FOLDER=%FOLDER_EXECUTABLE%\%%c"

    echo $ client.py -l !LABEL! -g !LOADGEN_LOG_FILE! -w !CMD! -L !OUT_FOLDER! -a %SERVER_IP% -n %NTP_SERVER% -o %OUTDIR% -j !LOADGEN_OTHER_FILES! 
    client.py -l !LABEL! -g !LOADGEN_LOG_FILE! -w !CMD! -L !OUT_FOLDER! -a %SERVER_IP% -n %NTP_SERVER% -o %OUTDIR% -j !LOADGEN_OTHER_FILES! 
)

::client.py -a 192.168.1.16  -n time.google.com -w C:\work\mlperf-power\run_mlperf-main-power.bat -L C:\work\mlperf-client-1.0.0\Qwen3_Intel_NativeOpenVINO_GPU_Default -g qwen3_executor.log -o OUTDIR -l qwen3
::client.py -a 192.168.1.16  -n time.google.com -w C:\work\mlperf-power\run_mlperf-main-power.bat -L C:\work\mlperf-client-1.0.0\Phi4mini_Intel_NativeOpenVINO_GPU_Default -g phi4mini_executor.log -o OUTDIR -l phi4mini
::client.py -a 192.168.1.16  -n time.google.com -w C:\work\mlperf-power\run_mlperf-main-power.bat -L C:\work\mlperf-client-1.0.0\Llama3.1_Intel_NativeOpenVINO_GPU_Default -g llama3_executor.log -o OUTDIR -l llama3
