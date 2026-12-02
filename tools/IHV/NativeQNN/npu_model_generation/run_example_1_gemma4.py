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

"""Run the Gemma4 Step-1 notebook non-interactively.

The Gemma4 notebook already accepts its configuration through environment
variables.  Keeping those values outside the notebook avoids modifying a
vendor tutorial and makes reruns reproducible.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import papermill as pm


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


def require_environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} must be set for Gemma4 Step 1.")
    return str(Path(value).expanduser().resolve())


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] != "gemma4":
        raise RuntimeError("This runner only supports gemma4.")

    sdk = resolve_qairt_sdk()
    output_dir = Path(os.environ.get("GEMMA4_STEP1_OUTPUT_DIR", "gemma4_step1_out")).resolve()
    cache_dir = Path(os.environ.get("GEMMA4_HF_CACHE", output_dir.parent / "gemma4_hf_cache")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ.update(
        {
            "IS_HEADLESS_EXECUTION": "true",
            "MODEL_ID": require_environment("GEMMA4_MODEL_ID"),
            "ACTIVATION_ENCODINGS_PATH": require_environment("GEMMA4_ACTIVATION_ENCODINGS_PATH"),
            "QNN_SDK_ROOT": str(sdk),
            "QAIRT_SDK_ROOT": str(sdk),
            "OUTPUT_DIR": str(output_dir),
            "CACHE_DIR": str(cache_dir),
            "MODEL_NAME": "gemma4",
            "TARGET_PLATFORM": "Windows",
            "PLATFORM_GEN": os.environ.get("GEMMA4_STEP1_PLATFORM_GEN", "3"),
        }
    )

    pm.execute_notebook(
        "gemma4.ipynb",
        "output-gemma4.ipynb",
        kernel_name="python",
        execution_timeout=-1,
    )


if __name__ == "__main__":
    main()
