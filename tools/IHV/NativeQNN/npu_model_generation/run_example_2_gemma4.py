# Copyright (c) 2026 Qualcomm Innovation Center, Inc. All rights reserved.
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

"""Run the Gemma4 Step-2 notebook for a Windows Snapdragon target."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import nbformat
import papermill as pm


TARGET_GENERATIONS = {"x2elite": 3}


def resolve_qairt_sdk() -> Path:
    configured_sdk = os.environ.get("QAIRT_SDK_ROOT") or os.environ.get("QNN_SDK_ROOT")
    if configured_sdk:
        sdk = Path(configured_sdk).expanduser().resolve()
    else:
        qairt_dir = next((directory / "qairt" for directory in (Path.cwd(), *Path.cwd().parents)
                          if (directory / "qairt").is_dir()), None)
        versions = sorted(path for path in qairt_dir.iterdir() if path.is_dir()) if qairt_dir else []
        if len(versions) != 1:
            raise RuntimeError(
                "Expected exactly one QAIRT SDK in a qairt directory above the notebook; "
                "set QAIRT_SDK_ROOT to select one explicitly."
            )
        sdk = versions[0].resolve()
    if not sdk.is_dir():
        raise RuntimeError(f"QAIRT SDK does not exist: {sdk}")
    return sdk


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in TARGET_GENERATIONS:
        valid_targets = ", ".join(TARGET_GENERATIONS)
        raise RuntimeError(f"Usage: {Path(sys.argv[0]).name} <{valid_targets}>")

    target = sys.argv[1]
    sdk = resolve_qairt_sdk()
    step1_output = Path(os.environ.get("GEMMA4_STEP1_OUTPUT_DIR", "../../../Step-1/base/gemma4_step1_out")).resolve()
    if not step1_output.is_dir():
        raise RuntimeError(f"Gemma4 Step-1 output does not exist: {step1_output}")

    output_dir = Path(f"gemma4_step2_{target}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        {
            "IS_HEADLESS_EXECUTION": "true",
            "GEN_INPUT_MODEL_DIR": str(step1_output),
            "IS_LMM": "false",
            "QAIRT_SDK_ROOT": str(sdk),
            "QNN_SDK_ROOT": str(sdk),
            "VIRTUAL_ENV": str(Path(sys.prefix).resolve()),
            "EXPORT_AR": "473",
            "EXPORT_CONTEXT_LENGTH": "8192",
            "EXPORT_SLIDING_CACHE_LENGTH": "512",
            "GEN_ARN": "32",
            "PREFILL_ARN": "128",
            "DESIRED_CL": "4096",
            "DESIRED_SCL": "768",
            "ENABLE_NATIVE_KV": "true",
            "TARGET_PLATFORM": "Windows",
            "PLATFORM_GEN": str(TARGET_GENERATIONS[target]),
            "PARALLEL": "true",
            "ENVIRONMENT": "prod",
            "OUTPUT_DIR": str(output_dir),
        }
    )

    # The vendor notebook hard-codes SoC 87 in the generated HTP config.
    # Use the selected NspTargets value instead. Keep the vendor notebook
    # pristine by executing a generated copy.
    input_notebook = Path("qnn_model_prepare.ipynb")
    updated_notebook = Path(f"updated-qnn_model_prepare-{target}.ipynb")
    notebook = nbformat.read(input_notebook, as_version=4)
    replacements = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        old_source = cell.source
        cell.source = cell.source.replace('"soc_id": 87,', '"soc_id": soc_id,')
        replacements += old_source.count('"soc_id": 87,')
    if replacements != 1:
        raise RuntimeError(
            f"Expected one hard-coded SoC ID in {input_notebook}, found {replacements}."
        )
    nbformat.write(notebook, updated_notebook)

    pm.execute_notebook(
        str(updated_notebook),
        f"output-qnn_model_prepare-{target}.ipynb",
        kernel_name="python",
        execution_timeout=-1,
    )


if __name__ == "__main__":
    main()
