# Optimizing AIMET Quantization workflow for Phi-4-mini-instruct & Llama-3.1-8B-Instruct model for SnapDragon devices

## Platform requirements
This notebook is intended to run on a machine with:
  * Ubuntu 22.04
  * NVIDIA driver version equivalent to 525.60.13
  * NVIDIA A100 GPU
  * QAIRT version = 2.51.200.261021

## Install Notebook for Phi4 mini instruct
Download Notebook Version **v1.0.2.261020** from https://qpm.qualcomm.com

1.) Use the notebook available at `Tutorial_for_Phi4_mini_instruct.zip` (unzip it first).

## Install Notebook for Llama3.1 8B instruct
Download Notebook Version **v1.0.2.261020** from https://qpm.qualcomm.com

1.) Use the notebook available at `Tutorial_for_Llama3_1.zip` (unzip it first).

## Install Notebook for Qwen3-8B
Download Notebook Version **v1.0.1.261021** from https://qpm.qualcomm.com

1.) Use the notebook available at `Tutorial_for_Qwen3_8B.zip` (unzip it first). For automation,
copy its contents into the runtime folder, place QAIRT at
`runtime-folder/qairt/<version>/`, and copy the Qwen3 automation runners into
that same runtime folder.

Note: Qwen3-8B's Step-1 has three separate sub-stages (spinquant -> adascale -> onnx export), each shipped
with its own requirements file (`qwen3_only_spinquant_requirements.txt`, `qwen3_8b_only_adascale_requirements.txt`,
`qwen3_8b_requirements_nb.txt` - the last one also covers Step-2). Create and activate Python environment
before running `run_npu_bin.sh`; the Qwen3 branch automatically transitions that environment between the stage
requirements.

Step-3 (`Step-3/target_wos/`) runs the produced bins on-device via `genie-t2t-run.exe`, same manual process as
llama3.1's/Phi4-14B-Reasoning's `Step-3/target_wos`. It ships `qwen3_genie_config.json` (4K context) and
`qwen3_genie_config_16k.json` (16K context) alongside the real `Qwen/Qwen3-8B` `tokenizer.json`.

Qwen3 generates `qwen3_npu.zip` and `qwen3_npu_hybrid.zip`.

## Install Notebook for Gemma4 E4B
Download Notebook Version **v1.0.2.261021** from https://qpm.qualcomm.com

1.) Copy the contents of the vendor tutorial's `model/` directory into a
runtime folder. This includes `Step-1`, `Step-2`, `genai_lib`, `llm_utils`,
and the other tutorial support directories.
2.) Copy `run_npu_bin.sh`, `run_example_1_gemma4.py`,
`run_example_2_gemma4.py`, and `download_gemma4_qat.py` into the same runtime
folder. Place QAIRT at `runtime-folder/qairt/<version>/`.
3.) Accept the Gemma4 E4B QAT repository license and authenticate with Hugging
Face if required (for example, `huggingface-cli login`).

The Gemma4 workflow downloads the QAT checkpoint and WikiText, performs
QAT-to-QDQ conversion, executes Step 1 and Windows GEN3/X2 Elite Step 2, and
generates `gemma4_npu.bin` plus `gemma4_npu_assets.zip` containing the six
embedding assets.

## Install Notebook for Flux2-Klein-4B
Download Notebook Version **v0.2.0.261023** from https://qpm.qualcomm.com/#/main/tools/details/Tutorial_for_Flux2_klein_4b_Compute

1.) Use the notebook available at `Tutorial_for_Flux2_klein_4B_Compute.zip` (unzip it first; notebook folder `flux2_klein/`) (folders `step1`, `step2`, `step3`).

Requirements (from the notebook README): Ubuntu 22.04 x86_64, NVIDIA A100 80GB GPU (about 30 GB VRAM for BF16/FP16, more than 40 GB for FP32), Python 3.10, AIMET-TORCH 2.29 and Qualcomm AI Runtime SDK 2.51 (unlike the other models, which use QAIRT 2.46). The Flux notebooks do not use this folder's `requirements.txt` for the model dependencies: the script installs `step1/requirements.txt` (plus `aimet-torch==2.29`, `torch<2.9`) and `step2/host_linux/requirements.txt` (plus `qairt-dev`) itself, so only `papermill`/`nbformat` from here are needed up front.

1. Copy `run_example_1.py`, `run_example_2.py` and `run_npu_bin.sh` into the `flux2_klein` folder.
2. Put the QAIRT SDK in `qairt/` next to `step1/`.
3. Clone the source model manually next to `qairt/` (requires `git-lfs` and a HuggingFace token with access to the model; the script exits with an error if the folder is missing):
   ```bash
   git lfs install
   git clone https://huggingface.co/black-forest-labs/FLUX.2-klein-4B
   ```
4. Run `bash run_npu_bin.sh` and enter `flux2klein`.

Intermediate outputs: `step1/flux_out/output` (quantized ONNX + encodings) and `step2/host_linux/prepare_out/assets` (context binaries).

Step-1 (AIMET quantize + ONNX export) and Step-2 (qairt convert + HTP context binaries, default resolution 1024x1024, override with the `RESOLUTIONS` env var) are driven through env vars instead of notebook rewriting. Output is the `flux-2-klein-4b/` folder (copy it as-is into the models folder) containing `text_encoder`, `fusion_node`, `transformer_{1,2,3}_of_3` and `vae_decoder` `.serialized.bin` files, named as the step3 node configs expect. Each step has its own requirements file, so the script re-installs dependencies between steps.

### Flux2-Klein-4B model folder layout

The folder the benchmark loads (`flux_2_klein_4b/`, placed in the models directory) has this structure:

```
flux_2_klein_4b/
  bn_denorm.json
  diffuser-inference.json
  htp_backend_ext_config_npu.json
  image-decoder.json
  qwen3-text-encoder.json
  scheduler.json
  flux-2-klein-4b/                      <- generated context binaries (Step-2 output)
    fusion_node.serialized.bin
    text_encoder.serialized.bin
    transformer_1_of_3.serialized.bin
    transformer_2_of_3.serialized.bin
    transformer_3_of_3.serialized.bin
    vae_decoder.serialized.bin
  tokenizer/
    tokenizer.json
```

The six JSON files come from `tools/IHV/NativeQNN/native_qnn_configs/flux_2_klein_4b/` and `tools/IHV/NativeQNN/backend_ext_configs/flux_2_klein_4b/` in this repo. The `.serialized.bin` files are the generated output of Step-2.

## Install dependencies
Ensure that you have installed docker and the NVIDIA docker2 runtime: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#docker

## Docker Environment setup
After unpacking this notebook package, use the following command to launch the container:

```bash
docker run --rm --gpus all --name=aimet-dev-torch-gpu -v $PWD:$PWD -w $PWD -v /etc/localtime:/etc/localtime:ro -v /etc/timezone:/etc/timezone:ro --network=host --ulimit core=-1 --ipc=host --shm-size=8G --cap-add=SYS_PTRACE --security-opt seccomp=unconfined -it artifacts.codelinaro.org/codelinaro-aimet/aimet-dev:latest.torch-gpu
```


### Install QAIRT

1. Extract the QAIRT 2.51.200.261021 version sdk using
```bash
wget https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.51.200.261021/v2.51.200.261021.zip
```
2. Unzip the sdk
```bash
unzip v2.51.200.261021.zip
```
3. Copy QAIRT inside notebook folder

## Clone Source Model

```bash
git lfs install
```

1. Clone source model Phi-4-mini-instruct inside notebook folder using below commands.

```bash
git clone https://huggingface.co/microsoft/Phi-4-mini-instruct
```

2. Clone source model Llama-3.1-8B-Instruct inside notebook folder using below commands.

```bash
git clone https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
```

### Execution Steps

1. Copy files "run_example_1_adascale.py", "run_example_1.py", "run_example_2.py", "run_example_2_sdx_elite.py", "run_example_2_agentic.py", "run_example_1_spinquant.py", "run_npu_bin.sh" and "requirements.txt" inside notebook folder.
2. Go inside folder of notebook and Run
```bash
pip install -r requirements.txt
```
```bash
bash run_npu_bin.sh
```
Enter `llama3.1`, `phi4mini`, `qwen3`, `gemma4`, or `flux2klein` when prompted.

Note: An agentic binary (with extended context lengths) is generated automatically alongside the regular binaries:
- For llama3.1, it is saved to the "llama3_agentic" folder.
- For phi4mini, it is saved to the "phi4mini_agentic" folder.
- For qwen3, it is saved to the "qwen3_agentic" folder.
