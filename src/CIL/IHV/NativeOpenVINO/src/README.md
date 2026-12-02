## Usage

```bash
# Base
mlperf-windows.exe -c llm/qwen3/Intel_NativeOpenVINO_GPU_Default.json
mlperf-windows.exe -c llm/qwen3/Intel_NativeOpenVINO_NPU_Default.json

mlperf-windows.exe -c llm/phi4mini/Intel_NativeOpenVINO_GPU_Default.json
mlperf-windows.exe -c llm/phi4mini/Intel_NativeOpenVINO_NPU_Default.json

mlperf-windows.exe -c agentic/qwen3/Intel_NativeOpenVINO_GPU.json
mlperf-windows.exe -c agentic/qwen3/Intel_NativeOpenVINO_NPU.json

mlperf-windows.exe -c image-gen/flux2klein/Intel_NativeOpenVINO_GPU.json

# Extended
mlperf-windows.exe -c llm/extended/Llama3.1/Intel_NativeOpenVINO_GPU_Default.json
mlperf-windows.exe -c llm/extended/Llama3.1/Intel_NativeOpenVINO_NPU_Default.json

mlperf-windows.exe -c agentic/extended/Llama3.1/Intel_NativeOpenVINO_GPU.json
mlperf-windows.exe -c agentic/extended/Llama3.1/Intel_NativeOpenVINO_NPU.json
```

An example config with files downloaded from web is available at `data/configs/vendors_default/llm/qwen3/Intel_NativeOpenVINO_GPU_Default.json`. If `LibraryPath` is not set within the config file, it allows the app to automatically download dependencies and unpack the builtin `IHV_NativeOpenVINO.dll`.

For img2txt, the harness passes the chat-template-rendered prompt through the
optional `prompt` and `prompt_size` IHV input fields.
NativeOpenVINO uses that prompt with the supplied RGB images in its GenAI VLM
pipeline; non-VLM scenarios leave these fields unset.

## Multi-token prediction (MTP) for img2txt

NativeOpenVINO can run the img2txt VLM pipeline with OpenVINO GenAI
multi-token prediction (MTP), a speculative decoding mode in which the model's
own MTP head drafts candidate tokens that the main model then verifies. MTP is
off by default and only affects img2txt; txt2txt and txt2img are unchanged.

### Requirements

- OpenVINO GenAI 2026.4.1.0 or newer.

Greedy search (`"search": { "method": "greedy" }` in the input file).
MTP accepts only greedy decoding; NativeOpenVINO forces greedy settings
while MTP is on.

### Enabling MTP

Set `"mtp": true` in the NativeOpenVINO EP `Config`. When it is `false` or
omitted, the pipeline is created without a draft and runs exactly as before.

On success the log shows
`MTP enabled: draft=<model dir>, num_assistant_tokens=<N>`.

### EP config

| Setting | Default / meaning |
| --- | --- |
| `mtp` | Optional boolean, default `false`. Enables MTP decoding for img2txt. |
| `num_assistant_tokens` | Optional positive integer, default 5. Number of candidate tokens the MTP head drafts per step. Used only when `mtp` is `true`; ignored otherwise. |

Example:

```json
{
  "SystemConfig": {
   ...
  },
  "Scenarios": [
    {
      "Name": "img2txt",
      ...
      "ExecutionProviders": [
        {
          "Name": "NativeOpenVINO",
          "Config": {
            "device_type": "GPU",
            "mtp": true,
            "num_assistant_tokens": 2
          }
        }
      ]
    }
  ]
}
```

To measure the effect, run the same config with `"mtp": false` and `"mtp": true`.
The main model verifies every drafted token, so greedy output is expected to
match; the speedup depends on how many drafted tokens are accepted for the
workload.

## Model Building

There are three steps to create the models

### 1. Create the model using optimum-cli

Optimum Intel provides a simple interface to optimize Transformer and Diffuser models, convert them to the OpenVINO Intermediate Representation (IR) format to run inference using OpenVINO Runtime.

#### 1.1. Installation

To install latest Optimum Intel release with required dependencies one can use `pip` as follows:

Download OpenVINO 2026.4.1: https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/2026.4.1/
 - Windows - windows/openvino_genai_windows_2026.4.1.0_x86_64.zip
 - Linux - linux/openvino_genai_ubuntu24_2026.4.1.0_x86_64.tar.gz

```bash
python --version
# Python 3.12.10
python -m venv .venv_ov-qwen38-ov26.4.1
.venv_ov-qwen38-ov26.4.1\Scripts\activate
python.exe -m pip install --upgrade pip
pip install --upgrade pip setuptools wheel
pip install -U "git+https://github.com/huggingface/optimum-intel.git" torchvision Pillow --extra-index-url https://download.pytorch.org/whl/cpu
pip freeze | grep -e transformers -e datasets -e fsspec -e numpy -e pandas -e optimum -e openvino -e olive -e torch

datasets==2.21.0
fsspec==2026.9.0
numpy==2.4.6
openvino==2026.4.1
openvino-genai==2026.4.1.0
openvino-tokenizers==2026.4.1.0
optimum==2.3.0
torch==2.14.1+cpu
transformers==5.15.1
```

#### 1.2. Convert model to OpenVINO IR format

Create the model from Hugging Face using following commands:

##### NPU models:
```bash
optimum-cli export openvino -m meta-llama/Llama-3.1-8B-Instruct --weight-format int4 --sym --group-size -1 --ratio 1 --all-layers --awq --scale-estimation --dataset=wikitext2 models_NativeOpenVINO/Llama-3.1-8B-Instruct_ov-int4-CHw
optimum-cli export openvino -m microsoft/Phi-4-mini-instruct --weight-format int4 --sym --group-size -1 --ratio 1 --awq --scale-estimation --dataset=wikitext2 --trust-remote-code --backup-precision int8_sym models_NativeOpenVINO/Phi-4-mini-instruct_ov-int4-CHw

```

##### GPU models:
```bash
optimum-cli export openvino -m meta-llama/Llama-3.1-8B-Instruct --weight-format int4 --sym --group-size -1 --ratio 0.99 --backup-precision int8_sym --all-layers --awq --scale-estimation --dataset=wikitext2 --trust-remote-code  --sensitivity-metric=weight_quantization_error models_NativeOpenVINO/Llama-3.1-8B-Instruct_ov-int4-GPU
optimum-cli export openvino -m microsoft/Phi-4-mini-instruct --weight-format int4 --sym --group-size 128 --ratio 1 --awq --scale-estimation --dataset=wikitext2 --trust-remote-code --backup-precision int8_sym models_NativeOpenVINO/Phi-4-mini-instruct_ov-int4-GRw
```

##### Qwen3 models:
```bash
# NPU
optimum-cli export openvino -m Qwen/Qwen3-8B --weight-format int4 --sym --group-size -1 --ratio 1 --awq --scale-estimation --dataset=wikitext2 models_NativeOpenVINO/Qwen3-8B_ov-int4-CHw
# GPU
optimum-cli export openvino -m Qwen/Qwen3-8B --weight-format int4 --sym --group-size 128 --ratio 1 --awq --scale-estimation --dataset=wikitext2 models_NativeOpenVINO/Qwen3-8B_ov-int4-GRw

# Text-To-Image
optimum-cli export openvino --model black-forest-labs/FLUX.2-klein-4B ov_flux.2-klein-4b models_NativeOpenVINO/FLUX.2-klein-4B_ov

# VLM
optimum-cli export openvino -m google/gemma-4-E4B-it --task image-text-to-text --weight-format int4 --group-size -1 --sym Gemma-4-E4B-it_int4_ov-sym
optimum-cli export openvino -m google/gemma-4-E4B-it --task image-text-to-text --weight-format int4 --group-size 128 --ratio 1 Gemma-4-E4B-it_int4_ov-asym

# pip install --no-deps "transformers==5.2"
optimum-cli export openvino -m Qwen/Qwen3.6-35B-A3B --task image-text-to-text --weight-format int4 --group-size-fallback ignore --group-size 64 --ratio 1.0 --trust-remote-code --sym  qwen_v3.6_35b_a3b
optimum-cli export openvino -m Qwen/Qwen3.8-27B --task image-text-to-text --weight-format int4 --trust-remote-code --group-size 128 --ratio 1.0 qwen3.8-27B-int4-ov

```

#### 1.3. Create IHV-OV-tokenizers.zip file

MLPerf Client require the tokenizer files inside a zip file.
- Select all final files with the exception of: openvino_model.bin and openvino_model.xml
- With the previous selection, Create zip file called IHV-OV-tokenizers.zip


## Additional Information

- Make sure you update your system with the latest NPU and GPU drivers available. (posteriori to: NPU  32.0.101.5540, GPU 32.0.101.9150)
- Ensure you have sufficient disk space and computational resources, as model conversion can be resource-intensive.
- For a comprehensive guide, refer to https://github.com/huggingface/optimum-intel
- "Export an LLM model via Hugging Face Optimum-Intel", https://docs.openvino.ai/2025/openvino-workflow-generative/inference-with-optimum-intel.html
- Make sure you include openvino_tokenizer.* and openvino_detokenizer.* into IHV-OV-tokenizers.zip
- Linux build was tested on Ubuntu 24.04
- [OpenVINO support setup guide for Linux AI PC](https://medium.com/openvino-toolkit/how-to-run-openvino-on-a-linux-ai-pc-52083ce14a98). Update NPU driver download link to the latest available on the GitHub.
