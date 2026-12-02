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
    model_id = os.path.abspath(os.path.join(qairt_path, "..", "adascale_dir_temp")) + "/"
elif model_name == "phi4mini":
    model_id = os.path.abspath("adascale_out")
    output_dir = os.path.abspath("output_dir")

    import aimet_torch

    htp_config_file = (
        Path(aimet_torch.__file__).resolve().parent
        / "common"
        / "quantsim_config"
        / "htp_quantsim_config_v81.json"
    )
    if not htp_config_file.is_file():
        print(f"Missing HTP config: {htp_config_file}")
        sys.exit(1)
elif model_name == "qwen3":
    model_id = os.path.abspath("adascale_out")
    os.environ["OUTPUT_DIR"] = os.path.abspath("onnx_out")
elif model_name == "flux2klein":
    # Flux notebooks are configured through env vars (pydantic settings), no notebook rewriting needed.
    # Use a local clone next to the qairt folder if present, otherwise let the notebook pull from HuggingFace.
    local_flux = os.path.abspath(os.path.join(qairt_path, "..", "FLUX.2-klein-4B"))
    model_id = local_flux if os.path.isdir(local_flux) else "black-forest-labs/FLUX.2-klein-4B"
    os.environ["QNN_SDK_ROOT"] = QNN_SDK_ROOT
    os.environ["MODEL_ID"] = model_id
    os.environ["OUTPUT_DIR"] = os.path.abspath("flux_out")
    os.environ["CACHE_DIR"] = os.path.abspath("hf_cache")
else:
    print(f"Model not supported")
    sys.exit(1)

print(f"QNN SDK ROOT: {QNN_SDK_ROOT} model_id: {model_id}")

parameters={"QNN_SDK_ROOT": QNN_SDK_ROOT, "model_id": model_id}
if model_name == "phi4mini":
    parameters["output_dir"] = output_dir
    parameters["htp_config_file"] = str(htp_config_file)
    parameters["nsp_target"] = "NspTargets.Windows.GEN3"



def modify_notebook(notebook_path, output_path, variable_changes):

    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    for cell in nb.cells:
        if cell.cell_type == "code" and isinstance(cell.source, str):
            for var_name, new_value in variable_changes.items():
                if model_name == "phi4mini" and var_name == "model_id":
                    pattern = r'^\s*model_id\s*=\s*["\'].*?["\'].*$'
                elif model_name == "phi4mini" and var_name == "QNN_SDK_ROOT":
                    pattern = r'^\s*QNN_SDK_ROOT\s*=\s*["\'].*?["\'].*$'
                elif model_name == "phi4mini" and var_name == "output_dir":
                    pattern = r'^\s*output_dir\s*=\s*["\'].*?["\'].*$'
                elif model_name == "phi4mini" and var_name == "htp_config_file":
                    pattern = r'^\s*htp_config_file\s*=.*$'
                elif model_name == "phi4mini" and var_name == "nsp_target":
                    pattern = r'^\s*nsp_target\s*=\s*NspTargets\.[A-Za-z]+\.GEN\d+\s*$'
                    replacement = f"nsp_target = {new_value}"
                    cell.source = re.sub(pattern, lambda _: replacement, cell.source, flags=re.MULTILINE)
                    continue
                elif model_name == "qwen3" and var_name == "QNN_SDK_ROOT":
                    pattern = r'^\s*QNN_SDK_ROOT\s*=\s*["\'].*?["\'].*$'
                elif model_name == "qwen3" and var_name == "model_id":
                    pattern = r'model_id\s*=\s*os\.getenv\(["\']MODEL_ID["\'].*\)\s*$'
                elif var_name == "model_id":
                    pattern = r'model_id\s*=\s*os\.getenv\(["\']MODEL_ID["\'](?:\s*,\s*[^)]*)?\)'
                elif var_name == "QNN_SDK_ROOT":
                    pattern = r'QNN_SDK_ROOT\s*=\s*os\.getenv\(["\']QNN_SDK_ROOT["\'](?:\s*,\s*[^)]*)?\)'
                replacement = f"{var_name} = {repr(new_value)}"
                cell.source = re.sub(pattern, lambda _: replacement, cell.source, flags=re.MULTILINE)

    with open(output_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

if model_name == "llama3.1":
    modify_notebook("llama3_1.ipynb", "updated-llama3.1.ipynb", parameters)
    pm.execute_notebook(
        "updated-llama3.1.ipynb",
        "output-llama3.1.ipynb",
        kernel_name="python"
    )
elif model_name == "phi4mini":
    modify_notebook("phi4.ipynb", "updated-phi4mini.ipynb", parameters)
    pm.execute_notebook(
        "updated-phi4mini.ipynb",
        "output-phi4mini.ipynb",
        kernel_name="python"
    )
elif model_name == "qwen3":
    modify_notebook("qwen3.ipynb", "updated-qwen3.ipynb", parameters)
    pm.execute_notebook(
        "updated-qwen3.ipynb",
        "output-qwen3.ipynb",
        kernel_name="python",
        execution_timeout=-1
    )
elif model_name == "flux2klein":
    pm.execute_notebook(
        "flux2_klein.ipynb",
        "output-flux2_klein.ipynb",
        kernel_name="python",
        execution_timeout=-1
    )
