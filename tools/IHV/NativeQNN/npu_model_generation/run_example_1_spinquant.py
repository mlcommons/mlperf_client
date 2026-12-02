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

import papermill as pm
import os, sys

model_name = sys.argv[1]

if model_name not in ("qwen3", "phi4mini"):
    print(f"Model not supported")
    sys.exit(1)

output_dir = os.path.abspath("spinquant_out")
os.makedirs(output_dir, exist_ok=True)
os.environ["OUTPUT_DIR"] = output_dir

print(f"OUTPUT_DIR: {output_dir}")

kernel_name = "python"

pm.execute_notebook(
    "spinquant.ipynb",
    "output-spinquant.ipynb",
    kernel_name=kernel_name,
    execution_timeout=-1
)
