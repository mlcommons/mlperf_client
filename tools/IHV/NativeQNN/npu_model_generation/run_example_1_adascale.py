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
    model_id = os.path.abspath(os.path.join(qairt_path, "..", "Llama-3.1-8B-Instruct")) + "/"
elif model_name == "phi4mini":
    model_id = os.path.abspath("spinquant_out")
    os.environ["ADASCALE_DIR"] = os.path.abspath("adascale_out")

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

    dataset_name = "c4-train.00000-of-01024.json"
    dataset_candidates = [
        os.environ.get("PHI4MINI_C4_DATASET_PATH"),
        os.path.abspath(os.path.join("..", dataset_name)),
        os.path.abspath(dataset_name),
    ]
    c4_dataset_json_path = next(
        (candidate for candidate in dataset_candidates if candidate and os.path.isfile(candidate)),
        None,
    )
    if c4_dataset_json_path is None:
        print(
            f"Missing {dataset_name}. Place it beside example1 or set "
            "PHI4MINI_C4_DATASET_PATH to its absolute path."
        )
        sys.exit(1)
elif model_name == "qwen3":
    # Adascale picks up from the spinquant checkpoint produced by run_example_1_spinquant.py
    model_id = os.path.abspath("spinquant_out")
    os.environ["ADASCALE_DIR"] = os.path.abspath("adascale_out")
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
else:
    print(f"Model not supported")
    sys.exit(1)

print(f"model_id: {model_id}")

parameters={"model_id": model_id}
if model_name == "phi4mini":
    parameters["htp_config_file"] = str(htp_config_file)
    parameters["c4_dataset_json_path"] = c4_dataset_json_path
    parameters["TARGET_PLATFORM"] = "Windows"
    parameters["PLATFORM_GEN"] = 3
if model_name == "qwen3":
    parameters["htp_config_file"] = str(htp_config_file)



def modify_notebook(notebook_path, output_path, variable_changes):

    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    for cell in nb.cells:
        if cell.cell_type == "code" and isinstance(cell.source, str):
            for var_name, new_value in variable_changes.items():
                if var_name == "model_id":
                    pattern = r'^(?P<prefix>\s*model_id\s*=\s*)(?P<q>["\'])(?P<val>.*?)(?P=q)\s*$'
                elif model_name == "qwen3" and var_name == "htp_config_file":
                    pattern = r'^\s*htp_config_file\s*=.*$'
                elif model_name == "phi4mini" and var_name == "htp_config_file":
                    pattern = r'^\s*htp_config_file\s*=.*$'
                elif model_name == "phi4mini" and var_name == "c4_dataset_json_path":
                    pattern = r'^\s*c4_dataset_json_path\s*=.*$'
                elif model_name == "phi4mini" and var_name == "TARGET_PLATFORM":
                    pattern = r'^\s*TARGET_PLATFORM\s*=.*$'
                elif model_name == "phi4mini" and var_name == "PLATFORM_GEN":
                    pattern = r'^\s*PLATFORM_GEN\s*=.*$'
                replacement = f"{var_name} = {repr(new_value)}"
                cell.source = re.sub(pattern, lambda _: replacement, cell.source, flags=re.MULTILINE)

    with open(output_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

if model_name == "llama3.1":
    modify_notebook("adascale.ipynb", "updated-adascale.ipynb", parameters)
    pm.execute_notebook(
        "updated-adascale.ipynb",
        "output-adascale.ipynb",
        kernel_name="python"
    )
elif model_name == "phi4mini":
    modify_notebook("adascale.ipynb", "updated-adascale.ipynb", parameters)
    pm.execute_notebook(
        "updated-adascale.ipynb",
        "output-adascale.ipynb",
        kernel_name="python"
    )
elif model_name == "qwen3":
    modify_notebook("adascale.ipynb", "updated-adascale.ipynb", parameters)
    pm.execute_notebook(
        "updated-adascale.ipynb",
        "output-adascale.ipynb",
        kernel_name="python",
        execution_timeout=-1
    )
