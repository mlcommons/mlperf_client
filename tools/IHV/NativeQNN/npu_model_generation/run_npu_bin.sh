#!/bin/bash
# Copyright (c) 2025-2026 Qualcomm Innovation Center, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

read -p "Enter model name for npu bin generation ex: llama3.1, phi4mini, qwen3, gemma4 or flux2klein: " model_name

chmod_success="chmod_success.stamp"

if [ ! -f "$chmod_success" ]; then

    chmod 777 -R *

    # Verify if chmod was successfull
    if [ $? -eq 0 ]; then
        echo "Permission set to 777 for current folder."
        touch "$chmod_success"
    else
        echo "Error setting permissions."
        exit 1
    fi
else 
    echo "Chmod already executed"
fi

if [ "$model_name" == "llama3.1" ]; then
    echo "Llama3.1"
    step1_adascale_success="step1_adascale_success.stamp"

    if [ ! -f "$step1_adascale_success" ]; then

        cp "run_example_1_adascale.py" "Step-1/"

        cd "Step-1"
        python run_example_1_adascale.py "$model_name"
        
        # Check if Step-1 script is executed successfully
        if [ $? -eq 0 ]; then
            echo "step1 adascale notebook python script executed successfully"
            cd "../"
            touch "$step1_adascale_success"
        else
            echo "Error running step1 adascale notebook python script."
            cd "../"
            exit 1
        fi
    else
        echo "Step 1 Adascale Notebook already executed"
    fi

    step1_success="step1_success.stamp"

    if [ ! -f "$step1_success" ]; then

        cp "run_example_1.py" "Step-1/"

        cd "Step-1"
        python run_example_1.py "$model_name"
        
        # Check if Step-1 script is executed successfully
        if [ $? -eq 0 ]; then
            echo "step1 notebook python script executed successfully"
            cd "../"
            touch "$step1_success"
        else
            echo "Error running step1 notebook python script."
            cd "../"
            exit 1
        fi
    else
        echo "Step 1 Notebook already executed"
    fi

    step2_success="step2_success.stamp"

    if [ ! -f "$step2_success" ]; then

        cp "run_example_2.py" "Step-2/host_linux/"

        cd "Step-2/host_linux/"
        python run_example_2.py "$model_name"
        
        # Check if example-2 script is executed successfully
        if [ $? -eq 0 ]; then
            echo "Step2 notebook python script executed successfully"
            cd "../../"
            touch "$step2_success"
        else
            echo "Error running step2 notebook python script."
            cd "../../"
            exit 1
        fi
    else
        echo "Step 2 Notebook already executed"
    fi
    
    copy_of_bins_success="copy_of_bins_success.stamp"
    if [ ! -f "$copy_of_bins_success" ]; then
        cp -r "Step-2/host_linux/assets/ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096" "./"
        if [ $? -eq 0 ]; then
            echo "Bins file copied successfully to current folder"
            touch "$copy_of_bins_success"
        else
            echo "Error copying Bins."
            exit 1
        fi
    else
        echo "Bins are already copied to current folder successfully"
    fi

    renaming_file_success="renaming_success.stamp"
    if [ ! -f "$renaming_file_success" ]; then
        parent_dir="ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096"
        cd "$parent_dir" || exit
        pwd
        

        for file in `ls .`; do
            echo "$file"    
        num=$(echo "$file" | cut -c 67)
            new_name="llama3_npu_${num}_of_6.bin"
            mv "$file" "$new_name"
            echo "Renamed $file to $new_name"
        done
        if [ $? -eq 0 ]; then
            echo "Bins file renamed successfully"
        else
            echo "Error in renaming the bins"
            cd ../
            exit 1
        fi
        cd ../
        touch "$renaming_file_success"
    else 
        echo "Bins are already renamed"
    fi
   
    zipped_command_success="zip_success.stamp"
    if [ ! -f "$zipped_command_success" ]; then
        cd "ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096"
        apt install zip
        zip "llama3_npu.zip" *
        if [ $? -eq 0 ]; then
            echo "copy llama3_npu.zip present in ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096 folder"
        else
            echo "Error in zipping the folder content of ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096"
            cd ../
            exit 1
        fi
        cd ../
        touch "$zipped_command_success"
    fi

    # Running Notebook for SDX Elite
    step2_sdx_elite_success="step2_sdx_elite_success.stamp"

    if [ ! -f "$step2_sdx_elite_success" ]; then
        Run Python Script

        cp "run_example_2_sdx_elite.py" "Step-2/host_linux/"

        cd "Step-2/host_linux/"
        python run_example_2_sdx_elite.py "$model_name"
        
        # Check if example-2 script is executed successfully
        if [ $? -eq 0 ]; then
            echo "step2 notebook python script executed successfully"
            cd "../../"
            touch "$step2_sdx_elite_success"
        else
            echo "Error running step2 notebook python script."
            cd "../../"
            exit 1
        fi
    else
        echo "Step 2 Notebook already executed"
    fi
    
    copy_of_bins_sdx_elite_success="copy_of_bins_sdx_elite_success.stamp"
    if [ ! -f "$copy_of_bins_sdx_elite_success" ]; then
        cp -r "Step-2/host_linux/assets/ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096/." "./ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096_sdx_elite/"
        if [ $? -eq 0 ]; then
            echo "Bins file copied successfully to current folder"
            touch "$copy_of_bins_sdx_elite_success"
        else
            echo "Error copying bins."
            exit 1
        fi
    else
        echo "Bins are already copied to current folder successfully"
    fi

    renaming_file_sdx_elite_success="renaming_sdx_elite_success.stamp"
    if [ ! -f "$renaming_file_sdx_elite_success" ]; then
        parent_dir="ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096_sdx_elite"
        cd "$parent_dir" || exit
        pwd
        

        for file in `ls .`; do
            echo "$file"    
        num=$(echo "$file" | cut -c 67)
            new_name="llama3_npu_${num}_of_6.bin"
            mv "$file" "$new_name"
            echo "Renamed $file to $new_name"
        done
        if [ $? -eq 0 ]; then
            echo "Bins file renamed successfully"
        else
            echo "Error in renaming the bins"
            cd ../
            exit 1
        fi
        cd ../
        touch "$renaming_file_sdx_elite_success"
    else 
        echo "Bins are already renamed"
    fi

    zipped_command_sdx_elite_success="zip_sdx_elite_success.stamp"
    if [ ! -f "$zipped_command_sdx_elite_success" ]; then
        cd "ar128_ar1_cl512_cl1024_cl2048_cl3072_cl4096_sdx_elite"
        apt install zip
        zip "llama3_npu_hybrid.zip" *
        if [ $? -eq 0 ]; then
            echo "copy llama3_npu_hybrid.zip present in ar128_ar1_cl512_cl1024_cl2048_cl3072_cl4096_sdx_elite"
        else
            echo "Error in zipping the folder content of ar128_ar1_cl512_cl1024_cl2048_cl3072_cl4096_sdx_elite"
            cd ../
            exit 1
        fi
        cd ../
        touch "$zipped_command_sdx_elite_success"
    fi

    # Agentic binary generation (extended CL_LIST)
    step2_agentic_success="step2_agentic_success.stamp"

    if [ ! -f "$step2_agentic_success" ]; then

        cp "run_example_2_agentic.py" "Step-2/host_linux/"

        cd "Step-2/host_linux/"
        python run_example_2_agentic.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "Step2 agentic notebook python script executed successfully"
            cd "../../"
            touch "$step2_agentic_success"
        else
            echo "Error running step2 agentic notebook python script."
            cd "../../"
            exit 1
        fi
    else
        echo "Step 2 Agentic Notebook already executed"
    fi

    copy_of_bins_agentic_success="copy_of_bins_agentic_success.stamp"
    if [ ! -f "$copy_of_bins_agentic_success" ]; then
        cp -r "Step-2/host_linux/assets/ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096_cl8192_cl10240_cl12288" "./"
        if [ $? -eq 0 ]; then
            echo "Bins file copied successfully to current folder"
            touch "$copy_of_bins_agentic_success"
        else
            echo "Error copying Bins."
            exit 1
        fi
    else
        echo "Bins are already copied to current folder successfully"
    fi

    renaming_agentic_success="renaming_agentic_success.stamp"
    if [ ! -f "$renaming_agentic_success" ]; then
        parent_dir="ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096_cl8192_cl10240_cl12288"
        cd "$parent_dir" || exit
        pwd

        for file in `ls .`; do
            echo "$file"
        num=$(echo "$file" | cut -c 67)
            new_name="llama3_npu_${num}_of_6.bin"
            mv "$file" "$new_name"
            echo "Renamed $file to $new_name"
        done
        if [ $? -eq 0 ]; then
            echo "Bins file renamed successfully"
        else
            echo "Error in renaming the bins"
            cd ../
            exit 1
        fi
        cd ../
        touch "$renaming_agentic_success"
    else
        echo "Bins are already renamed"
    fi

    zipped_agentic_success="zip_agentic_success.stamp"
    if [ ! -f "$zipped_agentic_success" ]; then
        mkdir -p "llama3_agentic"
        cd "ar128_ar32_cl512_cl1024_cl2048_cl3072_cl4096_cl8192_cl10240_cl12288"
        apt install zip
        zip "../llama3_agentic/llama3_npu.zip" *
        if [ $? -eq 0 ]; then
            echo "llama3_npu.zip created in llama3_agentic folder"
        else
            echo "Error in zipping the folder content"
            cd ../
            exit 1
        fi
        cd ../
        touch "$zipped_agentic_success"
    fi
elif [ "$model_name" == "phi4mini" ]; then
    echo "Phi4mini"
    # Steps: SpinQuant -> AdaScale -> ONNX export -> Step 2 for both targets and Agentic

    phi4mini_root="$(pwd)"
    phi4mini_spinquant_python="${PHI4MINI_SPINQUANT_PYTHON:-$phi4mini_root/spinquant_env/bin/python}"
    phi4mini_qairt_python="${PHI4MINI_QAIRT_PYTHON:-python}"

    if [ ! -x "$phi4mini_spinquant_python" ]; then
        echo "Error: Phi4 Mini SpinQuant Python was not found at $phi4mini_spinquant_python"
        echo "Create spinquant_env as documented, or set PHI4MINI_SPINQUANT_PYTHON."
        exit 1
    fi
    if ! command -v "$phi4mini_qairt_python" >/dev/null 2>&1 && [ ! -x "$phi4mini_qairt_python" ]; then
        echo "Error: Phi4 Mini QAIRT Python was not found: $phi4mini_qairt_python"
        echo "Activate qairt_vm, or set PHI4MINI_QAIRT_PYTHON."
        exit 1
    fi

    step1_spinquant_success="step1_spinquant_success.stamp"

    if [ ! -f "$step1_spinquant_success" ]; then

        cp "run_example_1_spinquant.py" "example1/"

        cd "example1"
        "$phi4mini_spinquant_python" run_example_1_spinquant.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "step1 spinquant notebook python script executed successfully"
            cd "../"
            touch "$step1_spinquant_success"
        else
            echo "Error running step1 spinquant notebook python script."
            cd "../"
            exit 1
        fi
    else
        echo "Step 1 SpinQuant Notebook already executed"
    fi

    step1_adascale_success="step1_adascale_success.stamp"

    if [ ! -f "$step1_adascale_success" ]; then

        cp "run_example_1_adascale.py" "example1/"

        cd "example1"
        "$phi4mini_qairt_python" run_example_1_adascale.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "step1 adascale notebook python script executed successfully"
            cd "../"
            touch "$step1_adascale_success"
        else
            echo "Error running step1 adascale notebook python script."
            cd "../"
            exit 1
        fi
    else
        echo "Step 1 Adascale Notebook already executed"
    fi

    step1_success="step1_success.stamp"

    if [ ! -f "$step1_success" ]; then

        cp "run_example_1.py" "example1/"

        cd "example1"
        "$phi4mini_qairt_python" run_example_1.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "step1 notebook python script executed successfully"
            cd "../"
            touch "$step1_success"
        else
            echo "Error running step1 notebook python script."
            cd "../"
            exit 1
        fi
    else
        echo "Step 1 Notebook already executed"
    fi

    # NPU normal -> SDX2 Elite
    step2_success="step2_success.stamp"

    if [ ! -f "$step2_success" ]; then

        cp "run_example_2.py" "example2/host_linux/"

        cd "example2/host_linux/"
        "$phi4mini_qairt_python" run_example_2.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "Step2 notebook python script executed successfully"
            cd "../../"
            touch "$step2_success"
        else
            echo "Error running step2 notebook python script."
            cd "../../"
            exit 1
        fi
    else
        echo "Step 2 Notebook already executed"
    fi

    copy_of_bins_success="copy_of_bins_success.stamp"
    if [ ! -f "$copy_of_bins_success" ]; then
        bin_dir=$(ls -d example2/host_linux/assets_phi4_mini_instruct_*_multigraph/*_cl4096_glymur 2>/dev/null | head -1)
        if [ -z "$bin_dir" ]; then
            echo "Error: could not find SDX2 Elite *_cl4096_glymur output directory"
            exit 1
        fi
        bin_count=$(find "$bin_dir" -maxdepth 1 -type f -name '*.serialized.bin' | wc -l)
        if [ "$bin_count" -ne 3 ]; then
            echo "Error: expected 3 Phi4 Mini SDX2 Elite serialized binaries, found $bin_count"
            exit 1
        fi
        rm -rf "./phi4mini_npu_assets"
        mkdir -p "./phi4mini_npu_assets"
        cp "$bin_dir"/*.serialized.bin "./phi4mini_npu_assets/"
        if [ $? -eq 0 ]; then
            echo "Bins file copied successfully to current folder"
            touch "$copy_of_bins_success"
        else
            echo "Error copying Bins."
            exit 1
        fi
    else
        echo "Bins are already copied to current folder successfully"
    fi

    renaming_file_success="renaming_success.stamp"
    if [ ! -f "$renaming_file_success" ]; then
        cd "phi4mini_npu_assets" || exit
        for file in *.serialized.bin; do
            num=$(echo "$file" | sed -n 's/.*_\([0-9]\+\)_of_3_.*/\1/p')
            new_name="phi4_mini_npu_${num}_of_3.bin"
            mv "$file" "$new_name"
            echo "Renamed $file to $new_name"
        done
        cd ../
        touch "$renaming_file_success"
    else
        echo "Bins are already renamed"
    fi

    zipped_command_success="zip_success.stamp"
    if [ ! -f "$zipped_command_success" ]; then
        cd "phi4mini_npu_assets"
        apt install zip
        zip "../phi4mini_npu.zip" *
        if [ $? -eq 0 ]; then
            echo "phi4mini_npu.zip created successfully"
        else
            echo "Error in zipping phi4mini_npu_assets"
            cd ../
            exit 1
        fi
        cd ../
        touch "$zipped_command_success"
    fi

    # SDX Elite
    step2_sdx_elite_success="step2_sdx_elite_success.stamp"

    if [ ! -f "$step2_sdx_elite_success" ]; then

        cp "run_example_2_sdx_elite.py" "example2/host_linux/"

        cd "example2/host_linux/"
        "$phi4mini_qairt_python" run_example_2_sdx_elite.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "step2 sdx elite notebook python script executed successfully"
            cd "../../"
            touch "$step2_sdx_elite_success"
        else
            echo "Error running step2 sdx elite notebook python script."
            cd "../../"
            exit 1
        fi
    else
        echo "Step 2 SDX Elite Notebook already executed"
    fi

    copy_of_bins_sdx_elite_success="copy_of_bins_sdx_elite_success.stamp"
    if [ ! -f "$copy_of_bins_sdx_elite_success" ]; then
        bin_dir=$(ls -d example2/host_linux/assets_phi4_mini_instruct_*_multigraph/*_cl4096_hamoa 2>/dev/null | head -1)
        if [ -z "$bin_dir" ]; then
            echo "Error: could not find SDX Elite *_cl4096_hamoa output directory"
            exit 1
        fi
        bin_count=$(find "$bin_dir" -maxdepth 1 -type f -name '*.serialized.bin' | wc -l)
        if [ "$bin_count" -ne 3 ]; then
            echo "Error: expected 3 Phi4 Mini SDX Elite serialized binaries, found $bin_count"
            exit 1
        fi
        rm -rf "./phi4mini_npu_hybrid_assets"
        mkdir -p "./phi4mini_npu_hybrid_assets"
        cp "$bin_dir"/*.serialized.bin "./phi4mini_npu_hybrid_assets/"
        if [ $? -eq 0 ]; then
            echo "Bins file copied successfully to current folder"
            touch "$copy_of_bins_sdx_elite_success"
        else
            echo "Error copying Bins."
            exit 1
        fi
    else
        echo "Bins are already copied to current folder successfully"
    fi

    renaming_file_sdx_elite_success="renaming_sdx_elite_success.stamp"
    if [ ! -f "$renaming_file_sdx_elite_success" ]; then
        cd "phi4mini_npu_hybrid_assets" || exit
        for file in *.serialized.bin; do
            num=$(echo "$file" | sed -n 's/.*_\([0-9]\+\)_of_3_.*/\1/p')
            new_name="phi4_mini_npu_${num}_of_3.bin"
            mv "$file" "$new_name"
            echo "Renamed $file to $new_name"
        done
        cd ../
        touch "$renaming_file_sdx_elite_success"
    else
        echo "Bins are already renamed"
    fi

    zipped_command_sdx_elite_success="zip_sdx_elite_success.stamp"
    if [ ! -f "$zipped_command_sdx_elite_success" ]; then
        cd "phi4mini_npu_hybrid_assets"
        apt install zip
        zip "../phi4mini_npu_hybrid.zip" *
        if [ $? -eq 0 ]; then
            echo "phi4mini_npu_hybrid.zip created successfully"
        else
            echo "Error in zipping phi4mini_npu_hybrid_assets"
            cd ../
            exit 1
        fi
        cd ../
        touch "$zipped_command_sdx_elite_success"
    fi

    # Agentic binary generation (extended CL_LIST)
    step2_agentic_success="step2_agentic_success.stamp"

    if [ ! -f "$step2_agentic_success" ]; then

        cp "run_example_2_agentic.py" "example2/host_linux/"

        cd "example2/host_linux/"
        "$phi4mini_qairt_python" run_example_2_agentic.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "Step2 agentic notebook python script executed successfully"
            cd "../../"
            touch "$step2_agentic_success"
        else
            echo "Error running step2 agentic notebook python script."
            cd "../../"
            exit 1
        fi
    else
        echo "Step 2 Agentic Notebook already executed"
    fi

    copy_of_bins_agentic_success="copy_of_bins_agentic_success.stamp"
    if [ ! -f "$copy_of_bins_agentic_success" ]; then
        bin_dir=$(ls -d example2/host_linux/assets_phi4_mini_instruct_*_multigraph/*_cl12288_glymur 2>/dev/null | head -1)
        if [ -z "$bin_dir" ]; then
            echo "Error: could not find SDX2 Elite agentic *_cl12288_glymur output directory"
            exit 1
        fi
        bin_count=$(find "$bin_dir" -maxdepth 1 -type f -name '*.serialized.bin' | wc -l)
        if [ "$bin_count" -ne 3 ]; then
            echo "Error: expected 3 Phi4 Mini agentic serialized binaries, found $bin_count"
            exit 1
        fi
        rm -rf "./phi4mini_agentic_assets"
        mkdir -p "./phi4mini_agentic_assets"
        cp "$bin_dir"/*.serialized.bin "./phi4mini_agentic_assets/"
        if [ $? -eq 0 ]; then
            echo "Bins file copied successfully to current folder"
            touch "$copy_of_bins_agentic_success"
        else
            echo "Error copying Bins."
            exit 1
        fi
    else
        echo "Bins are already copied to current folder successfully"
    fi

    renaming_agentic_success="renaming_agentic_success.stamp"
    if [ ! -f "$renaming_agentic_success" ]; then
        cd "phi4mini_agentic_assets" || exit
        for file in *.serialized.bin; do
            num=$(echo "$file" | sed -n 's/.*_\([0-9]\+\)_of_3_.*/\1/p')
            new_name="phi4_mini_npu_${num}_of_3.bin"
            mv "$file" "$new_name"
            echo "Renamed $file to $new_name"
        done
        cd ../
        touch "$renaming_agentic_success"
    else
        echo "Bins are already renamed"
    fi

    zipped_agentic_success="zip_agentic_success.stamp"
    if [ ! -f "$zipped_agentic_success" ]; then
        mkdir -p "phi4mini_agentic"
        cd "phi4mini_agentic_assets"
        apt install zip
        zip "../phi4mini_agentic/phi4mini_npu.zip" *
        if [ $? -eq 0 ]; then
            echo "phi4mini_npu.zip created in phi4mini_agentic folder"
        else
            echo "Error in zipping phi4mini_agentic_assets"
            cd ../
            exit 1
        fi
        cd ../
        touch "$zipped_agentic_success"
    fi
elif [ "$model_name" == "qwen3" ]; then
    echo "Qwen3-8B"
    # Steps: Step-1 spinquant -> Step-1 adascale -> Step-1 onnx export -> Step-2 qnn model prepare

    qwen3_env_name="${VIRTUAL_ENV##*/}"
    if [ -n "${CONDA_DEFAULT_ENV:-}" ]; then
        qwen3_env_name="$CONDA_DEFAULT_ENV"
    fi
    if [[ "$qwen3_env_name" != *qairt_vm* ]]; then
        echo "Error: activate a Python environment with qairt_vm in its name before running Qwen3."
        echo "Examples: qairt_vm_venv, qairt_vm, or venv_qairt_vm"
        exit 1
    fi

    qwen3_dependency_stage_stamp="qwen3_dependency_stage.stamp"

    qwen3_install_stage() {
        qwen3_stage="$1"
        if [ -f "$qwen3_dependency_stage_stamp" ] && \
            grep -Fxq "$qwen3_stage" "$qwen3_dependency_stage_stamp"; then
            echo "Qwen3 environment already configured for ${qwen3_stage}"
            return 0
        fi

        case "$qwen3_stage" in
            spinquant)
                qwen3_requirements_file="Step-1/spinquant_requirements.txt"
                ;;
            adascale)
                qwen3_requirements_file="Step-1/adascale_requirements.txt"
                ;;
            export)
                qwen3_requirements_file="Step-1/requirements.txt"
                ;;
            *)
                echo "Unknown Qwen3 dependency stage: $qwen3_stage"
                return 1
                ;;
        esac

        echo "Configuring the active Python environment for Qwen3 ${qwen3_stage}"
        python -m pip uninstall -y \
            aimet-torch datasets onnx onnx-ir onnx2torch onnx-graphsurgeon \
            onnxruntime onnxscript onnxsim safetensors tokenizers transformers \
            >/dev/null 2>&1 || true

        qwen3_requirements_without_overrides="$(mktemp)"
        grep -Ev '^(torch|torchvision|torchaudio|protobuf)==' \
            "${qwen3_requirements_file}" \
            > "${qwen3_requirements_without_overrides}"
        if ! python -m pip install -r "${qwen3_requirements_without_overrides}"; then
            rm -f "${qwen3_requirements_without_overrides}"
            return 1
        fi
        rm -f "${qwen3_requirements_without_overrides}"

        python -m pip install papermill || return 1
        python -m pip uninstall -y torch torchvision torchaudio >/dev/null 2>&1 || true
        python -m pip install torchvision==0.23.0 \
            --index-url https://download.pytorch.org/whl/cu128 \
            --no-deps || return 1
        python -m pip install torch==2.8.0 \
            --index-url https://download.pytorch.org/whl/cu128 || return 1
        if grep -q '^torchaudio==' "${qwen3_requirements_file}"; then
            python -m pip install torchaudio==2.1.2+cu121 \
                --index-url https://download.pytorch.org/whl/cu121 \
                --no-deps || return 1
        fi
        python -m pip install protobuf==3.20.3 --no-deps || return 1
        printf '%s\n' "$qwen3_stage" > "$qwen3_dependency_stage_stamp"
    }

    step1_spinquant_success="step1_spinquant_success.stamp"

    if [ ! -f "$step1_spinquant_success" ]; then

        qwen3_install_stage spinquant || exit 1

        cp "run_example_1_spinquant.py" "Step-1/"

        cd "Step-1"
        python run_example_1_spinquant.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "step1 spinquant notebook python script executed successfully"
            cd "../"
            touch "$step1_spinquant_success"
        else
            echo "Error running step1 spinquant notebook python script."
            cd "../"
            exit 1
        fi
    else
        echo "Step 1 Spinquant Notebook already executed"
    fi

    step1_adascale_success="step1_adascale_success.stamp"

    if [ ! -f "$step1_adascale_success" ]; then

        qwen3_install_stage adascale || exit 1

        cp "run_example_1_adascale.py" "Step-1/"

        cd "Step-1"
        python run_example_1_adascale.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "step1 adascale notebook python script executed successfully"
            cd "../"
            touch "$step1_adascale_success"
        else
            echo "Error running step1 adascale notebook python script."
            cd "../"
            exit 1
        fi
    else
        echo "Step 1 Adascale Notebook already executed"
    fi

    step1_success="step1_success.stamp"

    if [ ! -f "$step1_success" ]; then

        qwen3_install_stage export || exit 1

        cp "run_example_1.py" "Step-1/"

        cd "Step-1"
        python run_example_1.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "step1 qwen3 onnx export notebook python script executed successfully"
            cd "../"
            touch "$step1_success"
        else
            echo "Error running step1 qwen3 onnx export notebook python script."
            cd "../"
            exit 1
        fi
    else
        echo "Step 1 ONNX export Notebook already executed"
    fi

    step2_success="step2_success.stamp"

    if [ ! -f "$step2_success" ]; then

        qwen3_install_stage export || exit 1

        cp "run_example_2.py" "Step-2/host_linux/"

        cd "Step-2/host_linux/"
        python run_example_2.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "Step2 notebook python script executed successfully"
            cd "../../"
            touch "$step2_success"
        else
            echo "Error running step2 notebook python script."
            cd "../../"
            exit 1
        fi
    else
        echo "Step 2 Notebook already executed"
    fi

    copy_of_bins_success="copy_of_bins_success.stamp"
    if [ ! -f "$copy_of_bins_success" ]; then
        bin_dir="Step-2/host_linux/prepare_out/assets/ar128_ar1_cl512_cl1024_cl2048_cl3072_cl4096"
        if [ ! -d "$bin_dir" ]; then
            echo "Error: could not find $bin_dir"
            exit 1
        fi
        bin_count=$(find "$bin_dir" -maxdepth 1 -type f -name '*.serialized.bin' | wc -l)
        if [ "$bin_count" -ne 4 ]; then
            echo "Error: expected 4 Qwen3 serialized binaries in $bin_dir, found $bin_count"
            exit 1
        fi
        rm -rf "./qwen3_npu_assets"
        mkdir -p "./qwen3_npu_assets"
        cp "$bin_dir"/*.serialized.bin "./qwen3_npu_assets/"
        if [ $? -eq 0 ]; then
            echo "Bins file copied successfully to current folder"
            touch "$copy_of_bins_success"
        else
            echo "Error copying Bins."
            exit 1
        fi
    else
        echo "Bins are already copied to current folder successfully"
    fi

    renaming_file_success="renaming_success.stamp"
    if [ ! -f "$renaming_file_success" ]; then
        cd "qwen3_npu_assets" || exit
        for file in *.serialized.bin; do
            num=$(echo "$file" | sed -n 's/.*_\([0-9]\+\)_of_4\.serialized\.bin/\1/p')
            if [ -z "$num" ]; then
                echo "Error: unexpected Qwen3 binary filename: $file"
                cd ../
                exit 1
            fi
            new_name="qwen3_npu_${num}_of_4.bin"
            mv "$file" "$new_name"
            echo "Renamed $file to $new_name"
        done
        renamed_count=$(find . -maxdepth 1 -type f -name 'qwen3_npu_*_of_4.bin' | wc -l)
        if [ "$renamed_count" -ne 4 ]; then
            echo "Error: expected 4 renamed Qwen3 binaries, found $renamed_count"
            cd ../
            exit 1
        fi
        cd ../
        touch "$renaming_file_success"
    else
        echo "Bins are already renamed"
    fi

    zipped_command_success="zip_success.stamp"
    if [ ! -f "$zipped_command_success" ]; then
        cd "qwen3_npu_assets"
        apt install zip
        zip "../qwen3_npu.zip" *
        if [ $? -eq 0 ]; then
            echo "qwen3_npu.zip created successfully"
        else
            echo "Error in zipping qwen3_npu_assets"
            cd ../
            exit 1
        fi
        cd ../
        touch "$zipped_command_success"
    fi
    # X Elite uses Windows GEN2. Keep its Step-2 output separate from the
    # Windows GEN3 (X2 Elite) artifacts generated above.
    step2_xelite_success="step2_xelite_success.stamp"
    if [ ! -f "$step2_xelite_success" ]; then
        cp "run_example_2_sdx_elite.py" "Step-2/host_linux/"
        cd "Step-2/host_linux/" || exit 1
        python run_example_2_sdx_elite.py "$model_name"
        if [ $? -ne 0 ]; then
            echo "Error running Qwen3 Step 2 for X Elite (Windows GEN2)."
            cd ../../ || exit 1
            exit 1
        fi
        cd ../../ || exit 1
        touch "$step2_xelite_success"
    else
        echo "Qwen3 Step 2 X Elite notebook already executed"
    fi

    qwen3_xelite_bin_dir="Step-2/host_linux/prepare_out_xelite/assets/ar128_ar1_cl512_cl1024_cl2048_cl3072_cl4096"
    qwen3_xelite_assets="qwen3_npu_xelite_assets"
    qwen3_xelite_copy_success="copy_of_bins_xelite_success.stamp"
    if [ ! -f "$qwen3_xelite_copy_success" ]; then
        if [ ! -d "$qwen3_xelite_bin_dir" ]; then
            echo "Error: could not find $qwen3_xelite_bin_dir"
            exit 1
        fi
        qwen3_xelite_bin_count=$(find "$qwen3_xelite_bin_dir" -maxdepth 1 -type f -name '*.serialized.bin' | wc -l)
        if [ "$qwen3_xelite_bin_count" -ne 4 ]; then
            echo "Error: expected 4 Qwen3 X Elite serialized binaries, found $qwen3_xelite_bin_count"
            exit 1
        fi
        rm -rf "./$qwen3_xelite_assets"
        mkdir -p "./$qwen3_xelite_assets"
        cp "$qwen3_xelite_bin_dir"/*.serialized.bin "./$qwen3_xelite_assets/" || exit 1
        touch "$qwen3_xelite_copy_success"
    fi

    qwen3_xelite_rename_success="renaming_xelite_success.stamp"
    if [ ! -f "$qwen3_xelite_rename_success" ]; then
        cd "$qwen3_xelite_assets" || exit 1
        for file in *.serialized.bin; do
            num=$(echo "$file" | sed -n 's/.*_\([0-9]\+\)_of_4\.serialized\.bin/\1/p')
            if [ -z "$num" ]; then
                echo "Error: unexpected Qwen3 X Elite binary filename: $file"
                cd ../ || exit 1
                exit 1
            fi
            mv "$file" "qwen3_npu_${num}_of_4.bin" || exit 1
        done
        cd ../ || exit 1
        touch "$qwen3_xelite_rename_success"
    fi

    qwen3_xelite_zip_success="zip_xelite_success.stamp"
    if [ ! -f "$qwen3_xelite_zip_success" ]; then
        (cd "$qwen3_xelite_assets" && zip "../qwen3_npu_hybrid.zip" ./*) || exit 1
        touch "$qwen3_xelite_zip_success"
    fi

    qwen3_agentic_step2_success="qwen3_step2_agentic_success.stamp"
    if [ ! -f "$qwen3_agentic_step2_success" ]; then
        cp "run_example_2_agentic.py" "Step-2/host_linux/"
        cd "Step-2/host_linux/" || exit 1
        python run_example_2_agentic.py "$model_name"
        if [ $? -ne 0 ]; then
            echo "Error running Qwen3 agentic Step 2 notebook."
            cd ../../ || exit 1
            exit 1
        fi
        cd ../../ || exit 1
        touch "$qwen3_agentic_step2_success"
    else
        echo "Qwen3 agentic Step 2 notebook already executed"
    fi

    qwen3_agentic_bin_dir="Step-2/host_linux/prepare_out_agentic/assets/ar128_ar1_cl512_cl1024_cl2048_cl3072_cl4096_cl6656_cl8960_cl11008_cl15616"
    qwen3_agentic_assets="qwen3_agentic_assets"
    qwen3_agentic_copy_success="qwen3_copy_of_bins_agentic_success.stamp"
    if [ ! -f "$qwen3_agentic_copy_success" ]; then
        if [ ! -d "$qwen3_agentic_bin_dir" ]; then
            echo "Error: could not find $qwen3_agentic_bin_dir"
            exit 1
        fi
        qwen3_agentic_bin_count=$(find "$qwen3_agentic_bin_dir" -maxdepth 1 -type f -name '*.serialized.bin' | wc -l)
        if [ "$qwen3_agentic_bin_count" -ne 5 ]; then
            echo "Error: expected 5 Qwen3 agentic serialized binaries, found $qwen3_agentic_bin_count"
            exit 1
        fi
        rm -rf "./$qwen3_agentic_assets"
        mkdir -p "./$qwen3_agentic_assets"
        cp "$qwen3_agentic_bin_dir"/*.serialized.bin "./$qwen3_agentic_assets/" || exit 1
        touch "$qwen3_agentic_copy_success"
    fi

    qwen3_agentic_rename_success="qwen3_renaming_agentic_success.stamp"
    if [ ! -f "$qwen3_agentic_rename_success" ]; then
        cd "$qwen3_agentic_assets" || exit 1
        for file in *.serialized.bin; do
            num=$(echo "$file" | sed -n 's/.*_\([0-9]\+\)_of_5\.serialized\.bin/\1/p')
            if [ -z "$num" ]; then
                echo "Error: unexpected Qwen3 agentic binary filename: $file"
                cd ../ || exit 1
                exit 1
            fi
            mv "$file" "qwen3_npu_${num}_of_5.bin" || exit 1
        done
        cd ../ || exit 1
        touch "$qwen3_agentic_rename_success"
    fi

    qwen3_agentic_zip_success="qwen3_zip_agentic_success.stamp"
    if [ ! -f "$qwen3_agentic_zip_success" ]; then
        mkdir -p "qwen3_agentic"
        (cd "$qwen3_agentic_assets" && zip "../qwen3_agentic/qwen3_npu.zip" ./*) || exit 1
        touch "$qwen3_agentic_zip_success"
    fi
elif [ "$model_name" == "gemma4" ]; then
    echo "Gemma4 E4B"
    gemma4_root="$(pwd)"
    gemma4_step1_dir="$gemma4_root/Step-1/base"
    gemma4_step2_dir="$gemma4_root/Step-2/base/host_linux"

    if [ ! -d "$gemma4_step1_dir" ] || [ ! -d "$gemma4_step2_dir" ]; then
        echo "Error: Gemma4 Step-1 and Step-2 must be present in the working folder."
        exit 1
    fi
    python -m pip install papermill || exit 1

    gemma4_step1_success="gemma4_step1_success.stamp"
    if [ ! -f "$gemma4_step1_success" ]; then
        gemma4_qat_repository="${GEMMA4_QAT_REPOSITORY:-google/gemma-4-E4B-it-qat-mobile-transformers}"
        gemma4_qat_model_dir="${GEMMA4_QAT_MODEL_DIR:-$(pwd)/gemma4_qat_model}"
        case "$gemma4_qat_model_dir" in
            /*) ;;
            *) gemma4_qat_model_dir="$(pwd)/$gemma4_qat_model_dir" ;;
        esac
        gemma4_qdq_output_dir="${GEMMA4_QDQ_OUTPUT_DIR:-$(pwd)/gemma4_qdq_out}"
        case "$gemma4_qdq_output_dir" in
            /*) ;;
            *) gemma4_qdq_output_dir="$(pwd)/$gemma4_qdq_output_dir" ;;
        esac
        gemma4_qdq_encodings="$gemma4_qdq_output_dir/qat_activation_encodings.json"
        gemma4_qdq_venv="${GEMMA4_QDQ_VENV:-$(pwd)/.venv_gemma4_qdq}"
        case "$gemma4_qdq_venv" in
            /*) ;;
            *) gemma4_qdq_venv="$(pwd)/$gemma4_qdq_venv" ;;
        esac
        gemma4_qdq_success="gemma4_qdq_success.stamp"

        if [ ! -f "$gemma4_qdq_success" ] || [ ! -d "$gemma4_qdq_output_dir" ] || [ ! -f "$gemma4_qdq_encodings" ]; then
            if [ ! -x "$gemma4_qdq_venv/bin/python" ]; then
                python -m venv "$gemma4_qdq_venv" || exit 1
            fi
            "$gemma4_qdq_venv/bin/python" -m pip install -r "$gemma4_step1_dir/qat_to_qdq_requirements.txt" || exit 1
            if [ ! -f "$gemma4_qat_model_dir/config.json" ]; then
                "$gemma4_qdq_venv/bin/python" "$(pwd)/download_gemma4_qat.py" \
                    --repo-id "$gemma4_qat_repository" \
                    --output-dir "$gemma4_qat_model_dir" || exit 1
            fi
            (
                cd "$gemma4_step1_dir" || exit 1
                "$gemma4_qdq_venv/bin/python" qat_to_qdq_conversion.py \
                    --quant-dir "$gemma4_qat_model_dir" \
                    --qdq-dir "$gemma4_qdq_output_dir" \
                    --encodings-out "$gemma4_qdq_encodings" \
                    --device "${GEMMA4_QDQ_DEVICE:-cuda}"
            ) || exit 1
            touch "$gemma4_qdq_success"
        else
            echo "Gemma4 QAT-to-QDQ conversion already executed"
        fi

        if [ ! -d "$gemma4_qdq_output_dir" ] || [ ! -f "$gemma4_qdq_encodings" ]; then
            echo "Error: Gemma4 QAT-to-QDQ conversion did not produce the expected QDQ checkpoint and activation encodings."
            exit 1
        fi

        python -m pip install -r "$gemma4_step1_dir/requirements.txt" || exit 1
        cp "run_example_1_gemma4.py" "$gemma4_step1_dir/"
        cd "$gemma4_step1_dir" || exit 1
        export GEMMA4_MODEL_ID="$gemma4_qdq_output_dir"
        export GEMMA4_ACTIVATION_ENCODINGS_PATH="$gemma4_qdq_encodings"
        python run_example_1_gemma4.py || exit 1
        cd "$gemma4_root" || exit 1
        touch "$gemma4_step1_success"
    else
        echo "Gemma4 Step 1 notebook already executed"
    fi

    python -m pip install -r "$gemma4_step2_dir/requirements.txt" || exit 1
    for gemma4_target in x2elite; do
        gemma4_step2_success="gemma4_step2_${gemma4_target}_success.stamp"
        if [ ! -f "$gemma4_step2_success" ]; then
            cp "run_example_2_gemma4.py" "$gemma4_step2_dir/"
            cd "$gemma4_step2_dir" || exit 1
            python run_example_2_gemma4.py "$gemma4_target" || exit 1
            cd "$gemma4_root" || exit 1
            touch "$gemma4_step2_success"
        else
            echo "Gemma4 Step 2 ${gemma4_target} notebook already executed"
        fi
    done

    for gemma4_target in x2elite; do
        gemma4_output_dir="$gemma4_step2_dir/gemma4_step2_${gemma4_target}/assets"
        gemma4_binary_dir="$gemma4_output_dir/ar128_ar32_cl4096_scl768_natKV"
        gemma4_assets="gemma4_npu_${gemma4_target}_assets"
        gemma4_model_bin="gemma4_npu.bin"
        gemma4_package_success="gemma4_package_${gemma4_target}_success.stamp"
        if [ ! -f "$gemma4_package_success" ]; then
            gemma4_binary="$gemma4_binary_dir/ar128_ar32_cl4096_scl768_natKV.serialized.bin"
            if [ ! -f "$gemma4_binary" ]; then
                echo "Error: expected Gemma4 binary was not produced: $gemma4_binary"
                exit 1
            fi
            cp "$gemma4_binary" "./$gemma4_model_bin" || exit 1
            rm -rf "./$gemma4_assets"
            mkdir -p "./$gemma4_assets"
            for gemma4_asset in \
                embedding_int2_pcq_lut.bin embedding_int2_pcq_scale.bin embedding_int2_pcq_offset.bin \
                embed_tokens_per_layer_int2_pcq_lut.bin embed_tokens_per_layer_int2_pcq_scale.bin embed_tokens_per_layer_int2_pcq_offset.bin; do
                if [ ! -f "$gemma4_output_dir/$gemma4_asset" ]; then
                    echo "Error: expected Gemma4 asset was not produced: $gemma4_output_dir/$gemma4_asset"
                    exit 1
                fi
                cp "$gemma4_output_dir/$gemma4_asset" "./$gemma4_assets/" || exit 1
            done
            (cd "$gemma4_assets" && zip "../gemma4_npu_assets.zip" ./*) || exit 1
            touch "$gemma4_package_success"
        fi
    done
elif [ "$model_name" == "flux2klein" ]; then
    echo "Flux2-Klein-4B"
    # Run from the folder holding step1/, step2/ and qairt/ (Tutorial_for_Flux2_klein_4B_Compute/flux2_klein).
    # Steps: step1 AIMET quantize + onnx export -> step2 qairt convert + HTP context binaries (text_encoder,
    # fusion_node, transformer 1..3 of 3, vae_decoder).
    # The source model black-forest-labs/FLUX.2-klein-4B must be cloned manually next to qairt/ before running.

    flux_root="$(pwd)"
    flux_dependency_stage_stamp="flux2klein_dependency_stage.stamp"

    flux_install_stage() {
        flux_stage="$1"
        if [ -f "$flux_dependency_stage_stamp" ] &&             grep -Fxq "$flux_stage" "$flux_dependency_stage_stamp"; then
            echo "Flux2-Klein environment already configured for ${flux_stage}"
            return 0
        fi

        echo "Configuring the active Python environment for Flux2-Klein ${flux_stage}"
        case "$flux_stage" in
            step1)
                # torch must be pinned (not "<2.9"): the AIMET image ships torch 2.1.2, which would satisfy "<2.9" and stay,
                # but diffusers 0.37.1 needs torch>=2.4. torchvision must match the new torch.
                python -m pip install --no-cache-dir aimet-torch==2.29 torch==2.8.0 torchvision==0.23.0 || return 1
                python -m pip install --no-cache-dir -r "${flux_root}/step1/requirements.txt" || return 1
                # diffusers 0.37.1 needs peft>=0.17.0; the AIMET image ships an older peft that requirements.txt does not override
                python -m pip install --no-cache-dir "peft>=0.17.0" || return 1
                ;;
            step2)
                python -m pip install --no-cache-dir -r "${flux_root}/step2/host_linux/requirements.txt" || return 1
                python -m pip install --upgrade --no-cache-dir "qairt-dev[onnx]" || return 1
                ;;
            *)
                echo "Unknown Flux2-Klein dependency stage: $flux_stage"
                return 1
                ;;
        esac
        python -m pip install papermill || return 1
        printf '%s
' "$flux_stage" > "$flux_dependency_stage_stamp"
    }

    # The source model must be cloned manually beforehand (needs git-lfs and a HuggingFace token)
    if [ ! -d "FLUX.2-klein-4B" ]; then
        echo "Error: FLUX.2-klein-4B folder not found in $(pwd)."
        echo "Clone it first: git lfs install && git clone https://huggingface.co/black-forest-labs/FLUX.2-klein-4B"
        exit 1
    fi

    step1_success="step1_success.stamp"

    if [ ! -f "$step1_success" ]; then

        flux_install_stage step1 || exit 1

        cp "run_example_1.py" "step1/"

        cd "step1"
        python run_example_1.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "step1 flux2klein notebook python script executed successfully"
            cd "../"
            touch "$step1_success"
        else
            echo "Error running step1 flux2klein notebook python script."
            cd "../"
            exit 1
        fi
    else
        echo "Step 1 Notebook already executed"
    fi

    step2_success="step2_success.stamp"

    if [ ! -f "$step2_success" ]; then

        flux_install_stage step2 || exit 1

        cp "run_example_2.py" "step2/host_linux/"

        cd "step2/host_linux/"
        python run_example_2.py "$model_name"

        if [ $? -eq 0 ]; then
            echo "Step2 flux2klein notebook python script executed successfully"
            cd "../../"
            touch "$step2_success"
        else
            echo "Error running step2 flux2klein notebook python script."
            cd "../../"
            exit 1
        fi
    else
        echo "Step 2 Notebook already executed"
    fi

    # Collect the context binaries under the names expected by the step3 / app node configs
    # (flux-2-klein-4b/<name>.serialized.bin).
    copy_of_bins_success="copy_of_bins_success.stamp"
    if [ ! -f "$copy_of_bins_success" ]; then
        assets_dir="step2/host_linux/prepare_out/assets"
        rm -rf "./flux-2-klein-4b"
        mkdir -p "./flux-2-klein-4b"

        # Resolution-invariant models: assets/<model>/context_output/<model>.serialized.bin
        cp "$assets_dir/text_encoder/context_output/text_encoder.serialized.bin"             "./flux-2-klein-4b/text_encoder.serialized.bin" || { echo "Error copying text_encoder"; exit 1; }
        cp "$assets_dir/te_hidden_states_fusion/context_output/te_hidden_states_fusion.serialized.bin"             "./flux-2-klein-4b/fusion_node.serialized.bin" || { echo "Error copying fusion node"; exit 1; }

        # Resolution-varying weight-shared models:
        # assets/<res>_<model>/context_output/weight_sharing_model_<res>_<model>_socid*_arch*.serialized.bin
        for model in transformer_1_of_3 transformer_2_of_3 transformer_3_of_3 vae_decoder; do
            src=$(ls "$assets_dir"/*_${model}/context_output/weight_sharing_model_*_${model}_socid*_arch*.serialized.bin 2>/dev/null | head -1)
            if [ -z "$src" ]; then
                echo "Error: could not find context binary for $model under $assets_dir"
                exit 1
            fi
            cp "$src" "./flux-2-klein-4b/${model}.serialized.bin" || { echo "Error copying $model"; exit 1; }
        done

        bin_count=$(find "./flux-2-klein-4b" -maxdepth 1 -type f -name '*.serialized.bin' | wc -l)
        if [ "$bin_count" -ne 6 ]; then
            echo "Error: expected 6 Flux2-Klein serialized binaries, found $bin_count"
            exit 1
        fi
        echo "Bins file copied successfully to current folder"
        touch "$copy_of_bins_success"
    else
        echo "Bins are already copied to current folder successfully"
    fi
else
    echo "Model is not supported"
fi
