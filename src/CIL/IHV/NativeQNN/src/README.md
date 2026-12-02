## Usage
Pinned Qualcomm AI Runtime: `2.51.200.261021`.

QAIRT GENAI and its implementation in MLPerf require the cpu file generated from running instructions mentioned in [<code><b><path/to/mlperf_client_dev/tools/IHV/NativeQNN/cpu_model_generation/README.md></b></code>](../../../../../tools/IHV/NativeQNN/cpu_model_generation/README.md) 
and npu bin file generated from running instructions mentioned in [<code><b><path/to/mlperf_client_dev/tools/IHV/NativeQNN/npu_model_generation/README.md></b></code>](../../../../../tools/IHV/NativeQNN/npu_model_generation/README.md)

### Llama3 sample config

#### NPU-CPU
```
{
  "SystemConfig": {
    "Comment": "Llama 3.1 8B Instruct, Native QNN, NPU CPU, Base and Extended prompts",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "Llama3",
      "Models": [
        {
          "ModelName": "llama-3.1-8B-Instruct-qti",
          "FilePath": "file://models/llama3/llama3_cpu.bin",
          "DataFilePath": "file://models/llama3/llama3_npu_hybrid.zip",
          "TokenizerPath": "file://models/llama3/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/llama_3_1_8b_instruct/native_qnn_config_npu_cpu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/llama_3_1_8b_instruct/htp_backend_ext_config_npu_cpu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "file://prompts/llama3/content_generation/greedy-prompt_cot.39329.json",
          "file://prompts/llama3/content_generation/greedy-prompt_t0.677207.json",
          "file://prompts/llama3/creative_writing/greedy-prompt_niv.123362.json",
          "file://prompts/llama3/creative_writing/greedy-prompt_niv.77134.json",
          "file://prompts/llama3/structured_text/data_csv2json.json",
          "file://prompts/llama3/structured_text/events_ics2xml.json",
          "file://prompts/llama3/code_analysis/command_parser_cpp_2k.json",
          "file://prompts/llama3/code_analysis/performance_counter_group_cpp_2k.json",
          "file://prompts/llama3/intermediate4k/booksum_4k.json",
          "file://prompts/llama3/intermediate4k/downloader_cpp_4k.json"
        ],
        "extended": []
      },
      "AssetsPath": [],
      "ResultsVerificationFile": "file://data/generation-greedy-results-1.5.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU_CPU"
          }
        }
      ]
    }
  ]
}
```

#### NPU
```
{
  "SystemConfig": {
    "Comment": "Llama 3.1 8B Instruct, Native QNN, NPU, Base and Extended prompts, Snapdragon X2 Elite only",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "Llama3",
      "Models": [
        {
          "ModelName": "llama-3.1-8B-Instruct-qti",
          "FilePath": "file://models/llama3/llama3_cpu.bin",
          "DataFilePath": "file://models/llama3/llama3_npu.zip",
          "TokenizerPath": "file://models/llama3/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/llama_3_1_8b_instruct/native_qnn_config_npu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/llama_3_1_8b_instruct/htp_backend_ext_config_npu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "file://prompts/llama3/content_generation/greedy-prompt_cot.39329.json",
          "file://prompts/llama3/content_generation/greedy-prompt_t0.677207.json",
          "file://prompts/llama3/creative_writing/greedy-prompt_niv.123362.json",
          "file://prompts/llama3/creative_writing/greedy-prompt_niv.77134.json",
          "file://prompts/llama3/structured_text/data_csv2json.json",
          "file://prompts/llama3/structured_text/events_ics2xml.json",
          "file://prompts/llama3/code_analysis/command_parser_cpp_2k.json",
          "file://prompts/llama3/code_analysis/performance_counter_group_cpp_2k.json",
          "file://prompts/llama3/intermediate4k/booksum_4k.json",
          "file://prompts/llama3/intermediate4k/downloader_cpp_4k.json"
        ],
        "extended": []
      },
      "AssetsPath": [],
      "ResultsVerificationFile": "file://data/generation-greedy-results-1.5.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU"
          }
        }
      ]
    }
  ]
}
```

#### NPU-CPU Agentic
```
{
  "SystemConfig": {
    "Comment": "Llama 3.1 8B Instruct, Native QNN, NPU CPU, Agentic",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "Llama3",
      "Models": [
        {
          "ModelName": "llama-3.1-8B-Instruct-qti",
          "FilePath": "file://models/llama3_agentic/llama3_cpu.bin",
          "DataFilePath": "file://models/llama3_agentic/llama3_npu_hybrid.zip",
          "TokenizerPath": "file://models/llama3_agentic/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/llama_3_1_8b_instruct/native_qnn_config_npu_cpu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/llama_3_1_8b_instruct/htp_backend_ext_config_npu_cpu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "file://prompts/llama3_agentic/swe_agent/swe-agent-prompts.json"
        ],
        "extended": []
      },
      "AssetsPath": [
        "file://prompts/llama3_agentic/swe_agent/swe_warmup.md",
        "file://prompts/llama3_agentic/swe_agent/swe_system.md",
        "file://prompts/llama3_agentic/swe_agent/swe_user_0.md",
        "file://prompts/llama3_agentic/swe_agent/swe_user_1.md",
        "file://prompts/llama3_agentic/swe_agent/swe_user_2.md",
        "file://prompts/llama3_agentic/swe_agent/swe_agent_0.md",
        "file://prompts/llama3_agentic/swe_agent/swe_agent_1.md",
        "file://prompts/llama3_agentic/swe_agent/swe_agent_2.md",
        "file://prompts/llama3_agentic/tools_sandbox.zip"
      ],
      "ResultsVerificationFile": "file://data/generation-greedy-results-1.5.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU_CPU"
          }
        }
      ],
      "IsAgentic": true
    }
  ]
}
```

#### NPU Agentic
```
{
  "SystemConfig": {
    "Comment": "Llama 3.1 8B Instruct, Native QNN, NPU, Agentic",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "Llama3",
      "Models": [
        {
          "ModelName": "llama-3.1-8B-Instruct-qti",
          "FilePath": "file://models/llama3_agentic/llama3_cpu.bin",
          "DataFilePath": "file://models/llama3_agentic/llama3_npu.zip",
          "TokenizerPath": "file://models/llama3_agentic/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/llama_3_1_8b_instruct/native_qnn_config_npu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/llama_3_1_8b_instruct/htp_backend_ext_config_npu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "file://prompts/llama3_agentic/swe_agent/swe-agent-prompts.json"
        ],
        "extended": []
      },
      "AssetsPath": [
        "file://prompts/llama3_agentic/swe_agent/swe_warmup.md",
        "file://prompts/llama3_agentic/swe_agent/swe_system.md",
        "file://prompts/llama3_agentic/swe_agent/swe_user_0.md",
        "file://prompts/llama3_agentic/swe_agent/swe_user_1.md",
        "file://prompts/llama3_agentic/swe_agent/swe_user_2.md",
        "file://prompts/llama3_agentic/swe_agent/swe_agent_0.md",
        "file://prompts/llama3_agentic/swe_agent/swe_agent_1.md",
        "file://prompts/llama3_agentic/swe_agent/swe_agent_2.md",
        "file://prompts/llama3_agentic/tools_sandbox.zip"
      ],
      "ResultsVerificationFile": "file://data/generation-greedy-results-1.0.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU"
          }
        }
      ],
      "IsAgentic": true
    }
  ]
}
```

### Phi4mini sample config

#### NPU-CPU
```
{
  "SystemConfig": {
    "Comment": "Phi 4 Mini Instruct, Native QNN, NPU CPU",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "phi4mini",
      "Models": [
        {
          "ModelName": "Phi4-mini phi-4-mini-instruct-qti",
          "FilePath": "file://models/phi4mini/phi4mini_cpu.bin",
          "DataFilePath": "file://models/phi4mini/phi4mini_npu_hybrid.zip",
          "TokenizerPath": "file://models/phi4mini/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/phi_4_mini_instruct/native_qnn_config_npu_cpu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/phi_4_mini_instruct/htp_backend_ext_config_npu_cpu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "file://prompts/phi4mini/content_generation/greedy-prompt_cot.39329.json",
          "file://prompts/phi4mini/content_generation/greedy-prompt_t0.677207.json",
          "file://prompts/phi4mini/creative_writing/greedy-prompt_niv.123362.json",
          "file://prompts/phi4mini/creative_writing/greedy-prompt_niv.77134.json",
          "file://prompts/phi4mini/structured_text/data_csv2json.json",
          "file://prompts/phi4mini/structured_text/events_ics2xml.json",
          "file://prompts/phi4mini/code_analysis/command_parser_cpp_2k.json",
          "file://prompts/phi4mini/code_analysis/performance_counter_group_cpp_2k.json",
          "file://prompts/phi4mini/intermediate4k/booksum_4k.json",
          "file://prompts/phi4mini/intermediate4k/downloader_cpp_4k.json"
        ],
        "extended": []
      },
      "AssetsPath": [],
      "ResultsVerificationFile": "file://data/generation-greedy-results-1.5.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU_CPU"
          }
        }
      ]
    }
  ]
}
```

#### NPU
```
{
  "SystemConfig": {
    "Comment": "Phi 4 Mini Instruct, Native QNN, NPU",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "phi4mini",
      "Models": [
        {
          "ModelName": "Phi4-mini phi-4-mini-instruct-qti",
          "FilePath": "file://models/phi4mini/phi4mini_cpu.bin",
          "DataFilePath": "file://models/phi4mini/phi4mini_npu.zip",
          "TokenizerPath": "file://models/phi4mini/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/phi_4_mini_instruct/native_qnn_config_npu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/phi_4_mini_instruct/htp_backend_ext_config_npu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "file://prompts/phi4mini/content_generation/greedy-prompt_cot.39329.json",
          "file://prompts/phi4mini/content_generation/greedy-prompt_t0.677207.json",
          "file://prompts/phi4mini/creative_writing/greedy-prompt_niv.123362.json",
          "file://prompts/phi4mini/creative_writing/greedy-prompt_niv.77134.json",
          "file://prompts/phi4mini/structured_text/data_csv2json.json",
          "file://prompts/phi4mini/structured_text/events_ics2xml.json",
          "file://prompts/phi4mini/code_analysis/command_parser_cpp_2k.json",
          "file://prompts/phi4mini/code_analysis/performance_counter_group_cpp_2k.json",
          "file://prompts/phi4mini/intermediate4k/booksum_4k.json",
          "file://prompts/phi4mini/intermediate4k/downloader_cpp_4k.json"
        ],
        "extended": []
      },
      "AssetsPath": [],
      "ResultsVerificationFile": "file://data/generation-greedy-results-1.5.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU"
          }
        }
      ]
    }
  ]
}
```

#### NPU-CPU Agentic
```
{
  "SystemConfig": {
    "Comment": "Phi 4 Mini Instruct, Native QNN, NPU-CPU, Agentic",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "phi4mini",
      "Models": [
        {
          "ModelName": "Phi4-mini phi-4-mini-instruct-qti",
          "FilePath": "file://models/phi4mini_agentic/phi4mini_cpu.bin",
          "DataFilePath": "file://models/phi4mini_agentic/phi4mini_npu_hybrid.zip",
          "TokenizerPath": "file://models/phi4mini_agentic/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/phi_4_mini_instruct/native_qnn_config_npu_cpu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/phi_4_mini_instruct/htp_backend_ext_config_npu_cpu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "file://prompts/phi4mini_agentic/swe_agent/swe-agent-prompts.json"
        ],
        "extended": []
      },
      "AssetsPath": [
        "file://prompts/phi4mini_agentic/swe_agent/swe_warmup.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_system.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_user_0.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_user_1.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_user_2.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_agent_0.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_agent_1.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_agent_2.md",
        "file://prompts/phi4mini_agentic/tools_sandbox.zip"
      ],
      "ResultsVerificationFile": "file://data/generation-greedy-results-1.0.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU_CPU"
          }
        }
      ],
      "IsAgentic": true
    }
  ]
}
```

#### NPU Agentic
```
{
  "SystemConfig": {
    "Comment": "Phi 4 Mini Instruct, Native QNN, NPU, Agentic",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "phi4mini",
      "Models": [
        {
          "ModelName": "Phi4-mini phi-4-mini-instruct-qti",
          "FilePath": "file://models/phi4mini_agentic/phi4mini_cpu.bin",
          "DataFilePath": "file://models/phi4mini_agentic/phi4mini_npu.zip",
          "TokenizerPath": "file://models/phi4mini_agentic/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/phi_4_mini_instruct/native_qnn_config_npu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/phi_4_mini_instruct/htp_backend_ext_config_npu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "file://prompts/phi4mini_agentic/swe_agent/swe-agent-prompts.json"
        ],
        "extended": []
      },
      "AssetsPath": [
        "file://prompts/phi4mini_agentic/swe_agent/swe_warmup.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_system.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_user_0.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_user_1.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_user_2.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_agent_0.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_agent_1.md",
        "file://prompts/phi4mini_agentic/swe_agent/swe_agent_2.md",
        "file://prompts/phi4mini_agentic/tools_sandbox.zip"
      ],
      "ResultsVerificationFile": "file://data/generation-greedy-results-1.0.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU"
          }
        }
      ],
      "IsAgentic": true
    }
  ]
}
```

### Qwen3 sample config

#### NPU-CPU

Full file: `data/configs/vendors_default/llm/qwen3/Qualcomm_NativeQNN_NPU_CPU.json` (long prompt lists are shortened below).

```
{
  "SystemConfig": {
    "Comment": "Qwen 3 8B, Native QNN, NPU CPU",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "qwen3",
      "Models": [
        {
          "ModelName": "Qwen3",
          "FilePath": "file://models/qwen3/qwen3_cpu.bin",
          "DataFilePath": "file://models/qwen3/qwen3_npu.zip",
          "TokenizerPath": "https://client.mlcommons-storage.org/deps/2.5/scenario_files/models/qwen3/8b/WindowsML/GPU/DirectML/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/qwen_3_8b/native_qnn_config_npu_cpu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/qwen_3_8b/htp_backend_ext_config_npu_cpu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "https://client.mlcommons-storage.org/deps/2.5/scenario_files/llm/prompts/qwen3/8b/content_generation/greedy-prompt_cot.39329.json",
          "https://client.mlcommons-storage.org/deps/2.5/scenario_files/llm/prompts/qwen3/8b/content_generation/greedy-prompt_niv.415874.json"
        ],
        "extended": []
      },
      "AssetsPath": [],
      "ResultsVerificationFile": "https://client.mlcommons-storage.org/deps/2.5/scenario_files/llm/generation-greedy-results.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU_CPU"
          }
        }
      ]
    }
  ]
}
```

#### NPU

Full file: `data/configs/vendors_default/llm/qwen3/Qualcomm_NativeQNN_NPU.json` (long prompt lists are shortened below).

```
{
  "SystemConfig": {
    "Comment": "Qwen 3 8B, Native QNN, NPU",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "qwen3",
      "Models": [
        {
          "ModelName": "Qwen3",
          "FilePath": "file://models/qwen3/qwen3_cpu.bin",
          "DataFilePath": "file://models/qwen3/qwen3_npu.zip",
          "TokenizerPath": "https://client.mlcommons-storage.org/deps/2.5/scenario_files/models/qwen3/8b/WindowsML/GPU/DirectML/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/qwen_3_8b/native_qnn_config_npu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/qwen_3_8b/htp_backend_ext_config_npu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "https://client.mlcommons-storage.org/deps/2.5/scenario_files/llm/prompts/qwen3/8b/content_generation/greedy-prompt_cot.39329.json",
          "https://client.mlcommons-storage.org/deps/2.5/scenario_files/llm/prompts/qwen3/8b/content_generation/greedy-prompt_niv.415874.json"
        ],
        "extended": []
      },
      "AssetsPath": [],
      "ResultsVerificationFile": "https://client.mlcommons-storage.org/deps/2.5/scenario_files/llm/generation-greedy-results.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU"
          }
        }
      ]
    }
  ]
}
```

#### NPU Agentic

Full file: `data/configs/vendors_default/agentic/qwen3/Qualcomm_NativeQNN_NPU.json` (long prompt lists are shortened below).

```
{
  "SystemConfig": {
    "Comment": "Qwen 3 8B, Native QNN, NPU, Agentic",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "qwen3",
      "Models": [
        {
          "ModelName": "Qwen3",
          "FilePath": "file://models/qwen3/qwen3_cpu.bin",
          "DataFilePath": "file://models/qwen3/qwen3_npu.zip",
          "TokenizerPath": "https://client.mlcommons-storage.org/deps/2.5/scenario_files/models/qwen3/8b/WindowsML/GPU/DirectML/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/qwen_3_8b/native_qnn_config_npu_agentic.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/qwen_3_8b/htp_backend_ext_config_npu_agentic.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "https://client.mlcommons-storage.org/deps/2.5/scenario_files/agentic/prompts/qwen3/8b/swe_agent/swe-agent-prompts.json",
          "https://client.mlcommons-storage.org/deps/2.5/scenario_files/agentic/prompts/qwen3/8b/data_agent/da-agent-scenario.json"
        ],
        "extended": [
          "https://client.mlcommons-storage.org/deps/2.5/scenario_files/agentic/prompts/qwen3/8b/dr_agent/dr-agent-prompts.json",
          "https://client.mlcommons-storage.org/deps/2.5/scenario_files/agentic/prompts/qwen3/8b/data_agent2/da2-agent-scenario.json"
        ]
      },
      "AssetsPath": [
        "https://client.mlcommons-storage.org/deps/2.5/scenario_files/agentic/prompts/qwen3/8b/swe_agent/swe_warmup.md",
        "https://client.mlcommons-storage.org/deps/2.5/scenario_files/agentic/prompts/qwen3/8b/swe_agent/swe_system.md"
      ],
      "ResultsVerificationFile": "https://client.mlcommons-storage.org/deps/2.5/scenario_files/llm/generation-greedy-results.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU"
          }
        }
      ],
      "IsAgentic": true
    }
  ]
}
```

### Gemma4 E4B sample config

#### NPU

Full file: `data/configs/vendors_default/llm/experimental/gemma4-e4b/Qualcomm_NativeQNN_NPU.json` (long prompt lists are shortened below).

```
{
  "SystemConfig": {
    "Comment": "Gemma 4 E4B, Native QNN, NPU",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "gemma4-e4b",
      "Models": [
        {
          "ModelName": "Gemma-4-E4B-qti",
          "FilePath": "file://models/gemma_4/gemma4_npu.bin",
          "DataFilePath": "file://models/gemma_4/gemma4_npu_assets.zip",
          "TokenizerPath": "https://client.mlcommons-storage.org/deps/2.5/scenario_files/models/gemma4/e4b-it/GGML/tokenizer.zip",
          "NativeQNNConfigPath": "file://tools/IHV/NativeQNN/native_qnn_configs/gemma_4_e4b/native_qnn_config_npu.json",
          "HtpBackendExtConfigPath": "file://tools/IHV/NativeQNN/backend_ext_configs/gemma_4_e4b/htp_backend_ext_config_npu.json"
        }
      ],
      "InputFilePath": {
        "base": [
          "https://client.mlcommons-storage.org/deps/2.5/scenario_files/llm/prompts/gemma4/e4b-it/content_generation/greedy-prompt_cot.39329.json",
          "https://client.mlcommons-storage.org/deps/2.5/scenario_files/llm/prompts/gemma4/e4b-it/content_generation/greedy-prompt_niv.415874.json"
        ],
        "extended": []
      },
      "AssetsPath": [],
      "ResultsVerificationFile": "",
      "DataVerificationFile": "",
      "Iterations": 3,
      "WarmUp": 1,
      "Delay": 5,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU"
          }
        }
      ]
    }
  ]
}
```

### Flux2-Klein-4B sample config

#### NPU

Full file: `data/configs/vendors_default/image-gen/flux2klein/Qualcomm_NativeQNN_NPU.json` (long prompt lists are shortened below).

```
{
  "SystemConfig": {
    "Comment": "Flux 2 Klein 4B, Native QNN, NPU",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "flux2klein",
      "Models": [
        {
          "ModelName": "flux_2_klein_4b",
          "ModelBaseName": "flux_2_klein_4b",
          "FilePath": "file://models/flux_2_klein_4b/qwen3-text-encoder.json"
        }
      ],
      "InputFilePath": [
        "https://client.mlcommons-storage.org/deps/2.5/scenario_files/image/prompts/flux2/klein_4b/multi_seed_prompts.json"
      ],
      "AssetsPath": [],
      "ResultsVerificationFile": "",
      "DataVerificationFile": "",
      "Iterations": 4,
      "WarmUp": 1,
      "Delay": 0,
      "ExecutionProviders": [
        {
          "Name": "NativeQNN",
          "Config": {
            "device_type": "NPU"
          }
        }
      ]
    }
  ]
}
```

## Targeting one Snapdragon: `device_soc`

A QNN model is compiled for one HTP generation, so a model built for
Snapdragon X2 Elite should not be offered on a Snapdragon X Elite (and the
other way round). Ship one config per model and tag each with the SoC it was
built for:

```json
"ExecutionProviders": [
  {
    "Name": "NativeQNN",
    "Config": {
      "device_type": "NPU",
      "device_soc": "X2Elite"
    }
  }
]
```

The IHV answers the harness's `API_IHV_QueryDeviceSupport` (see
[docs/IHV_API.md](../../../../../docs/IHV_API.md)) from this key; the harness
never reads it. `snapdragon_soc.cpp` reads the host SoC from the OS
(`ProcessorNameString` on Windows, `/proc` on Linux) and matches the tag with
case, spaces, `-` and `_` ignored. A tag can name:

| Tag | Matches |
|---|---|
| a family: `X1Elite`, `X1Plus`, `X1`, `X2Elite`, `X2EliteExtreme`, `X2Plus` | that family; `X2Elite` also matches an X2 Elite Extreme |
| a generation: `X1`, `X2` | every family of that generation |
| a part-number prefix: `X1E78100`, `X2E88` | parts starting with it |

Prefer the generation tag. QNN bins are built per HTP architecture, which is
the same across a generation (X1: v73, X2: v81), so `X1` covers X1 Elite,
X1 Plus, Snapdragon X and the Dev Kit. Family tags depend on the brand string
naming the tier: an X2 Elite Extreme that reports only its part number
(`X2 18-core X2E96100`) is read as `X2Elite`.

What each device gets back:

| Host | `supported` | `reason` | `details_json` |
|---|---|---|---|
| matches the tag | 1 | | `{"preferred": true, "soc": "X2Elite", "part_number": "X2E88100"}` |
| another Snapdragon | 0 | `requires X2Elite, found X1E78100` | `{"preferred": false, ...}` |
| Snapdragon older than X1 (8cx, 7c) | 0 | `requires X2Elite, found <brand string>` | `{"preferred": false, ...}` |
| not a Snapdragon, or no brand string | 1 | | `{"preferred": true, ...}`: the check fails open |
| no `device_soc` in the config | 1 | | `{}`: no opinion |

So with an `X1Elite` and an `X2Elite` config side by side:

- **CLI:** on an X1 Elite, the X2 config is skipped with
  `requires X2Elite, found X1E78100`; `-e` lists the device with that reason.
- **GUI:** the X2 config is greyed out with "Not supported: requires X2Elite,
  found X1E78100" and hidden by "Show only runnable". A tagged config that
  matches outranks an untagged one for the same model, so it is marked
  "(Recommended)".

## FAQ

### What devices does this backend support?

This backend supports Snapdragon (R) X Elite  device.

### Is QAIRT used to run all the models?

Yes. All the models use Qualcomm AI Runtime(QAIRT) for execution for current version.

### Path for QAIRT SDK

Default path is '<cmake-build-dir>\_deps\native_qnn_qairt_sdk-src\2.51.200.261021', unless a local QAIRT path is provided explicitly in cmake with `-DQNN_INSTALL_DIR=<path-to-qairt>` (for example `C:\Qualcomm\AIStack\QAIRT\2.51.200.261021`).