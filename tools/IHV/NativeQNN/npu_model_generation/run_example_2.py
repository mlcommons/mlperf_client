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

import papermill as pm
import os, sys
import nbformat
import re
from pathlib import Path

model_name = sys.argv[1]


def find_qairt_path():
    for directory in (Path.cwd(), *Path.cwd().parents):
        candidate = directory / "qairt"
        if candidate.is_dir():
            return str(candidate)
    return None

print("#=====================================Setting up qairt sdk path============================================#")
qairt_path = find_qairt_path()
if qairt_path is None:
    print("Qualcomm's QAIRT SDK is not present in a qairt directory above the notebook, please ensure that it is present.")
    sys.exit(1)
qairt_path = os.path.abspath(qairt_path)
qairt_version_path = os.listdir(qairt_path)[0]
print(f"Qairt Version Used: {qairt_version_path}")
QNN_SDK_ROOT = os.path.join(qairt_path, qairt_version_path) + "/"
if model_name == "llama3.1":
    model_dir = os.path.abspath(os.path.join(qairt_path, "..", "Step-1/output_dir")) + "/"
elif model_name == "phi4mini":
    model_dir = os.path.abspath(os.path.join(qairt_path, "..", "example1/output_dir")) + "/"
elif model_name == "qwen3":
    model_dir = os.path.abspath("../../Step-1/onnx_out")
elif model_name == "flux2klein":
    model_dir = os.path.abspath(os.path.join(qairt_path, "..", "step1/flux_out/output"))
else:
    print(f"Model not supported")
    sys.exit(1)

print(f"QNN SDK ROOT: {QNN_SDK_ROOT} MODELS_DIR: {model_dir}")

parameters={"QNN_SDK_ROOT": QNN_SDK_ROOT, "MODELS_DIR": model_dir}

if model_name == "qwen3":
    output_dir = os.path.abspath("prepare_out")
    os.makedirs(output_dir, exist_ok=True)
    os.environ["OUTPUT_DIR"] = output_dir
    print(f"OUTPUT_DIR: {output_dir}")

if model_name == "flux2klein":
    # Flux step2 notebook is configured purely through env vars, no notebook rewriting needed.
    output_dir = os.path.abspath("prepare_out")
    os.makedirs(output_dir, exist_ok=True)
    os.environ["OUTPUT_DIR"] = output_dir
    os.environ["INPUT_MODEL_DIR"] = model_dir
    os.environ["QNN_SDK_ROOT"] = QNN_SDK_ROOT
    os.environ.setdefault("RESOLUTIONS", "1024x1024")
    print(f"OUTPUT_DIR: {output_dir} INPUT_MODEL_DIR: {model_dir} RESOLUTIONS: {os.environ['RESOLUTIONS']}")

def to_raw_string(s):
    return s.replace('\\', '\\\\')

def modify_notebook(notebook_path, output_path, variable_changes):

    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    pattern = r''
    replacement = r''
    for cell in nb.cells:
        if cell.cell_type == "code":
            for var_name, new_value in variable_changes.items():
                if var_name == "MODELS_DIR" and model_name == "llama3.1":
                    pattern = re.compile(r'MODELS_DIR\s*=\s*Path\(\s*os\.getenv\(\s*["\']INPUT_MODEL_DIR["\']\s*, \s*[^)]+\)\s*\)')
                    replacement = f'MODELS_DIR = Path("{to_raw_string(new_value)}")'
                    print("Replacement: " + replacement)
                elif var_name == "MODELS_DIR" and model_name == "phi4mini":
                    pattern = re.compile(r'MODELS_DIR\s*=\s*Path\(\s*os\.getenv\(\s*["\']INPUT_MODEL_DIR["\'].*\)\s*\)\s*$', re.MULTILINE)
                    replacement = f'MODELS_DIR = Path("{to_raw_string(new_value)}")'
                    print("Replacement: " + replacement)
                elif var_name == "MODELS_DIR" and model_name == "qwen3":
                    pattern = re.compile(r'MODELS_DIR\s*=\s*Path\(\s*os\.getenv\(\s*["\']INPUT_MODEL_DIR["\'].*\)\s*\)\s*$', re.MULTILINE)
                    replacement = f'MODELS_DIR = Path("{to_raw_string(new_value)}")'
                    print("Replacement: " + replacement)
                elif var_name == "QNN_SDK_ROOT" and (model_name == "llama3.1"):
                    pattern = re.compile(r'^\s*QNN_SDK_ROOT\s*=\s*os\.getenv\(\s*["\']QNN_SDK_ROOT["\']\s*,\s*[^)]*\)\s*$',re.MULTILINE)
                    replacement = f'QNN_SDK_ROOT = Path("{to_raw_string(new_value)}")'
                    print("Replacement: " + replacement)
                elif var_name == "QNN_SDK_ROOT" and model_name == "phi4mini":
                    pattern = re.compile(r'QNN_SDK_ROOT\s*=\s*os\.getenv\(\s*[\'"]QNN_SDK_ROOT[\'"],\s*[^)]+\)')
                    replacement = f'QNN_SDK_ROOT = "{to_raw_string(new_value)}"'
                    print("Replacement: " + replacement)
                elif var_name == "QNN_SDK_ROOT" and model_name == "qwen3":
                    pattern = re.compile(r'QNN_SDK_ROOT\s*=\s*Path\(\s*os\.getenv\(\s*["\']QNN_SDK_ROOT["\']\s*,\s*[^)]+\)\s*\)')
                    replacement = f'QNN_SDK_ROOT = Path("{to_raw_string(new_value)}")'
                    print("Replacement: " + replacement)
                else:
                    pattern = re.compile(r'QNN_SDK_ROOT\s*=\s*Path\((["\']).*?\1\)')
                    replacement = f'QNN_SDK_ROOT = Path("{to_raw_string(new_value)}")'
                    print("Replacement: " + replacement)

                lines = cell.source.splitlines()
                new_lines = [pattern.sub(lambda _: replacement, line) for line in lines]
                cell.source = "\n".join(new_lines)

    with open(output_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

if model_name == "llama3.1":
    modify_notebook("qnn_model_prepare.ipynb", "updated_qnn_model_prepare.ipynb", parameters)
    pm.execute_notebook(
        "updated_qnn_model_prepare.ipynb",
        "output_qnn_model_prepare.ipynb",
        kernel_name="python",
        execution_timeout=-1
    )
elif model_name == "phi4mini":
    modify_notebook("qnn_model_prepare.ipynb", "updated_qnn_model_prepare_phi4mini.ipynb", parameters)
    pm.execute_notebook(
        "updated_qnn_model_prepare_phi4mini.ipynb",
        "output_qnn_model_prepare_phi4mini.ipynb",
        kernel_name="python",
        execution_timeout=-1
    )
elif model_name == "qwen3":
    modify_notebook("qnn_model_prepare_qairt.ipynb", "updated_qnn_model_prepare_qairt.ipynb", parameters)
    pm.execute_notebook(
        "updated_qnn_model_prepare_qairt.ipynb",
        "output_qnn_model_prepare_qairt.ipynb",
        kernel_name="python",
        execution_timeout=-1
    )
elif model_name == "flux2klein":
    pm.execute_notebook(
        "qnn_model_prepare.ipynb",
        "output_qnn_model_prepare.ipynb",
        kernel_name="python",
        execution_timeout=-1
    )
