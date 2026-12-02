// Derived from DIN-Deploy (flux2_dx_backend.cpp, helpers/dx_helper.h).
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// DirectX 12 compute sampling for the WindowsML FLUX.2 pipeline. The latents,
// the transformer's noise output and the VAE input live in D3D12 buffers shared
// with the TensorRT-RTX execution provider through ONNX Runtime's graphics
// interop API. The Euler update and the latent post-processing (unpack, batch
// norm, unpatchify) run as D3D12 compute shaders, so no latent data goes through
// the CPU between denoising steps.

#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <Windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "winml/onnxruntime_cxx_api.h"

namespace cil::IHV::infer::dx {

using Microsoft::WRL::ComPtr;

inline void Check(HRESULT hr, const char* what) {
  if (FAILED(hr)) {
    char message[256];
    snprintf(message, sizeof(message), "%s failed, HRESULT=0x%08X", what,
             static_cast<unsigned>(hr));
    throw std::runtime_error(message);
  }
}

struct Buffer {
  ComPtr<ID3D12Resource> resource;
  size_t size = 0;
  D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;

  D3D12_GPU_VIRTUAL_ADDRESS GpuAddress() const {
    return resource->GetGPUVirtualAddress();
  }
};

// Shapes and constants the sampler needs from the FLUX pipeline configuration.
struct SamplerParams {
  int64_t batch = 1;
  int64_t channels = 128;     // packed latent channels
  int64_t grid_height = 64;   // packed 2x2 patch grid
  int64_t grid_width = 64;
  std::vector<float> bn_mean;
  std::vector<float> bn_std;  // sqrt(running_var + epsilon)
  // The text encoder writes prompt_embeds [1, seq, dim] into a shared buffer and the
  // sampler copies it to every batch slot of the transformer's input on the GPU.
  bool with_embeddings = false;
  int64_t sequence_length = 0;
  int64_t embed_dim = 0;
  // When set, the VAE output lands in a shared buffer and a shader converts it
  // to packed 8-bit RGB on the GPU (readable with ReadRgb).
  int64_t image_height = 0;
  int64_t image_width = 0;

  size_t ImageElements() const {
    return static_cast<size_t>(grid_height * grid_width * channels);
  }
};

class Sampler {
 public:
  using Log = std::function<void(const std::string&)>;

  Sampler(Ort::ConstEpDevice ep_device, Ort::SyncStream& stream,
          const SamplerParams& params, const Log& log)
      : interop_(Ort::GetInteropApi()),
        ep_device_(ep_device),
        stream_(stream),
        params_(params),
        image_elements_(params.ImageElements()),
        total_elements_(params.ImageElements() *
                        static_cast<size_t>(params.batch)) {
    if (params_.bn_mean.size() != static_cast<size_t>(params_.channels) ||
        params_.bn_std.size() != params_.bn_mean.size())
      throw std::invalid_argument("Batch norm statistics do not match the latent channels");
    CreateDevice(log);
    InitInterop(log);
    CreateSharedFence();
    CreateBuffers();
    CreatePipelines();
    UploadBatchNorm();
    log("DirectX sampler ready: " + std::to_string(total_elements_) +
        " latent elements");
  }

  Sampler(const Sampler&) = delete;
  Sampler& operator=(const Sampler&) = delete;

  ~Sampler() {
    // Release the imported tensors before the importer and interop scope.
    hidden_tensor_ = Ort::Value{nullptr};
    noise_tensor_ = Ort::Value{nullptr};
    latent_tensor_ = Ort::Value{nullptr};
    text_embed_tensor_ = Ort::Value{nullptr};
    embeddings_tensor_ = Ort::Value{nullptr};
    sample_tensor_ = Ort::Value{nullptr};
    for (auto& memory : imported_memory_) {
      if (memory.memory) interop_.ReleaseExternalMemoryHandle(memory.memory);
      if (memory.shared_handle) CloseHandle(memory.shared_handle);
    }
    if (tensor_importer_)
      interop_.ReleaseExternalResourceImporter(tensor_importer_);
    if (semaphore_) interop_.ReleaseExternalSemaphoreHandle(semaphore_);
    if (fence_importer_)
      interop_.ReleaseExternalResourceImporter(fence_importer_);
    if (fence_handle_) CloseHandle(fence_handle_);
    if (interop_active_) {
      if (OrtStatus* status = interop_.DeinitGraphicsInteropForEpDevice(ep_device_))
        Ort::GetApi().ReleaseStatus(status);
    }
    if (retire_event_) CloseHandle(retire_event_);
    if (wait_event_) CloseHandle(wait_event_);
  }

  // The imported ORT tensors to bind to the transformer and the VAE decoder.
  Ort::Value& Hidden() { return hidden_tensor_; }
  Ort::Value& Noise() { return noise_tensor_; }
  Ort::Value& Latent() { return latent_tensor_; }
  bool HasRgb() const { return params_.image_height > 0 && params_.image_width > 0; }
  Ort::Value& Sample() { return sample_tensor_; }  // VAE output [batch, 3, H, W]

  // Converts the VAE output to packed 8-bit RGB (clamp((x + 1) / 2) * 255, rounded
  // to nearest even, like flux::AppendRgb) after the ORT work up to `after`, and
  // queues the copy into the readback buffer. Returns the fence value to wait for.
  uint64_t ConvertRgb(uint64_t after) {
    Check(queue_->Wait(fence_.Get(), after), "D3D12 Wait");
    const uint32_t zero = 0;
    const uint32_t height = static_cast<uint32_t>(params_.image_height);
    const uint32_t width = static_cast<uint32_t>(params_.image_width);
    struct {
      uint32_t total_words;
      uint32_t image_bytes;
      uint32_t plane;
    } constants{static_cast<uint32_t>(rgb_.size / 4), height * width * 3, height * width};
    Begin();
    RecordUpload(flag_, &zero, sizeof(zero));  // clears the non-finite flag
    Transition(sample_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(rgb_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Transition(flag_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    list_->SetComputeRootSignature(rgb_signature_.Get());
    list_->SetPipelineState(rgb_pipeline_.Get());
    list_->SetComputeRoot32BitConstants(0, 3, &constants, 0);
    list_->SetComputeRootShaderResourceView(1, sample_.GpuAddress());
    list_->SetComputeRootUnorderedAccessView(2, rgb_.GpuAddress());
    list_->SetComputeRootUnorderedAccessView(3, flag_.GpuAddress());
    list_->Dispatch((constants.total_words + 255) / 256, 1, 1);
    UavBarrier(rgb_);
    UavBarrier(flag_);
    Transition(rgb_, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(flag_, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list_->CopyBufferRegion(rgb_readback_.resource.Get(), 0, rgb_.resource.Get(), 0, rgb_.size);
    list_->CopyBufferRegion(flag_readback_.resource.Get(), 0, flag_.resource.Get(), 0, sizeof(uint32_t));
    Transition(sample_, D3D12_RESOURCE_STATE_COMMON);
    Transition(rgb_, D3D12_RESOURCE_STATE_COMMON);
    Transition(flag_, D3D12_RESOURCE_STATE_COMMON);
    Execute();
    return SignalD3d12();
  }

  // Copies the converted images (back to back, H*W*3 bytes each) out of the readback
  // buffer. Call after WaitHost() of the value ConvertRgb returned.
  void ReadRgb(std::vector<uint8_t>& output) {
    void* mapped = nullptr;
    D3D12_RANGE flag_range{0, sizeof(uint32_t)};
    Check(flag_readback_.resource->Map(0, &flag_range, &mapped), "Map flag readback");
    const uint32_t non_finite = *static_cast<const uint32_t*>(mapped);
    D3D12_RANGE none{0, 0};
    flag_readback_.resource->Unmap(0, &none);
    if (non_finite) throw std::runtime_error("vae_decoder: non-finite output");
    D3D12_RANGE range{0, rgb_.size};
    Check(rgb_readback_.resource->Map(0, &range, &mapped), "Map RGB readback");
    const auto* bytes = static_cast<const uint8_t*>(mapped);
    output.insert(output.end(), bytes, bytes + rgb_.size);
    rgb_readback_.resource->Unmap(0, &none);
  }

  bool HasEmbeddings() const { return params_.with_embeddings; }
  Ort::Value& TextEmbedding() { return text_embed_tensor_; }  // text encoder output
  Ort::Value& Embeddings() { return embeddings_tensor_; }     // transformer input

  // Copies the text encoder output into every batch slot of the transformer's
  // encoder_hidden_states buffer, after the ORT work up to `after`.
  uint64_t CopyEmbeddings(uint64_t after) {
    Check(queue_->Wait(fence_.Get(), after), "D3D12 Wait");
    Begin();
    Transition(text_embed_, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(embeddings_, D3D12_RESOURCE_STATE_COPY_DEST);
    const size_t one = text_embed_.size;
    for (int64_t image = 0; image < params_.batch; ++image)
      list_->CopyBufferRegion(embeddings_.resource.Get(),
                              static_cast<UINT64>(image) * one,
                              text_embed_.resource.Get(), 0, one);
    Transition(text_embed_, D3D12_RESOURCE_STATE_COMMON);
    Transition(embeddings_, D3D12_RESOURCE_STATE_COMMON);
    Execute();
    const uint64_t done = SignalD3d12();
    WaitOrt(done);
    return done;
  }

  // Copies the initial latents into the shared buffer; the ORT stream waits.
  void UploadLatents(std::span<const float> latents) {
    if (latents.size() != total_elements_)
      throw std::invalid_argument("Unexpected initial latent size");
    Begin();
    RecordUpload(hidden_, latents.data(), latents.size() * sizeof(float));
    Execute();
    WaitOrt(SignalD3d12());
  }

  // Marks the work queued so far on the ORT stream; returns the fence value.
  uint64_t SignalOrt() {
    const uint64_t value = ++fence_value_;
    Ort::ThrowOnError(
        interop_.SignalSemaphore(fence_importer_, semaphore_, stream_, value));
    return value;
  }

  // Blocks the host until the shared fence reaches the value.
  void WaitHost(uint64_t value) {
    if (fence_->GetCompletedValue() >= value) return;
    Check(fence_->SetEventOnCompletion(value, wait_event_),
          "SetEventOnCompletion");
    WaitForSingleObject(wait_event_, INFINITE);
  }

  // hidden += (t_next - t_curr) * noise, after the ORT work up to `after`.
  uint64_t Euler(float t_curr, float t_next, uint64_t after) {
    Check(queue_->Wait(fence_.Get(), after), "D3D12 Wait");
    struct {
      float t_curr;
      float t_next;
      uint32_t total_elements;
    } constants{t_curr, t_next, static_cast<uint32_t>(total_elements_)};
    Begin();
    Transition(hidden_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Transition(noise_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    list_->SetComputeRootSignature(euler_signature_.Get());
    list_->SetPipelineState(euler_pipeline_.Get());
    list_->SetComputeRoot32BitConstants(0, 3, &constants, 0);
    list_->SetComputeRootUnorderedAccessView(1, hidden_.GpuAddress());
    list_->SetComputeRootShaderResourceView(2, noise_.GpuAddress());
    list_->Dispatch((constants.total_elements + 255) / 256, 1, 1);
    UavBarrier(hidden_);
    Transition(hidden_, D3D12_RESOURCE_STATE_COMMON);
    Transition(noise_, D3D12_RESOURCE_STATE_COMMON);
    Execute();
    const uint64_t done = SignalD3d12();
    WaitOrt(done);
    return done;
  }

  // Unpacks, denormalizes and unpatchifies the latents for the VAE decoder.
  uint64_t Postprocess() {
    struct {
      uint32_t channels;
      uint32_t grid_height;
      uint32_t grid_width;
      uint32_t patch_height;
      uint32_t patch_width;
      uint32_t total_elements;
      uint32_t image_elements;
    } constants{static_cast<uint32_t>(params_.channels),
                static_cast<uint32_t>(params_.grid_height),
                static_cast<uint32_t>(params_.grid_width),
                2,
                2,
                static_cast<uint32_t>(total_elements_),
                static_cast<uint32_t>(image_elements_)};
    Begin();
    Transition(hidden_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(latent_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Transition(bn_mean_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(bn_std_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    list_->SetComputeRootSignature(post_signature_.Get());
    list_->SetPipelineState(post_pipeline_.Get());
    list_->SetComputeRoot32BitConstants(0, 7, &constants, 0);
    list_->SetComputeRootShaderResourceView(1, hidden_.GpuAddress());
    list_->SetComputeRootUnorderedAccessView(2, latent_.GpuAddress());
    list_->SetComputeRootShaderResourceView(3, bn_mean_.GpuAddress());
    list_->SetComputeRootShaderResourceView(4, bn_std_.GpuAddress());
    list_->Dispatch((constants.total_elements + 255) / 256, 1, 1);
    UavBarrier(latent_);
    Transition(hidden_, D3D12_RESOURCE_STATE_COMMON);
    Transition(latent_, D3D12_RESOURCE_STATE_COMMON);
    Transition(bn_mean_, D3D12_RESOURCE_STATE_COMMON);
    Transition(bn_std_, D3D12_RESOURCE_STATE_COMMON);
    Execute();
    const uint64_t done = SignalD3d12();
    WaitOrt(done);
    return done;
  }

 private:
  struct Slot {
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    Buffer upload;
    size_t upload_offset = 0;
    uint64_t retire_value = 0;
  };

  struct ImportedMemory {
    HANDLE shared_handle = nullptr;
    OrtExternalMemoryHandle* memory = nullptr;
  };

  static constexpr size_t kSlots = 3;

  // Finds the DXGI adapter of the ORT device: by LUID when ORT reports one,
  // otherwise by PCI vendor and device id.
  ComPtr<IDXGIAdapter1> FindAdapter(const Log& log) {
    std::optional<uint64_t> luid;
    const auto metadata = ep_device_.Device().Metadata().GetKeyValuePairs();
    if (const auto it = metadata.find("LUID"); it != metadata.end()) {
      char* end = nullptr;
      const uint64_t value = std::strtoull(it->second.c_str(), &end, 0);
      if (end != it->second.c_str()) luid = value;
    }
    const uint32_t vendor = ep_device_.Device().VendorId();
    const uint32_t device = ep_device_.Device().DeviceId();

    ComPtr<IDXGIFactory1> factory;
    Check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    ComPtr<IDXGIAdapter1> selected;
    unsigned matches = 0;
    for (UINT index = 0;; ++index) {
      ComPtr<IDXGIAdapter1> adapter;
      const HRESULT result = factory->EnumAdapters1(index, &adapter);
      if (result == DXGI_ERROR_NOT_FOUND) break;
      Check(result, "EnumAdapters1");
      DXGI_ADAPTER_DESC1 desc{};
      Check(adapter->GetDesc1(&desc), "GetDesc1");
      if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
      const uint64_t adapter_luid =
          (static_cast<uint64_t>(static_cast<uint32_t>(desc.AdapterLuid.HighPart))
           << 32) |
          static_cast<uint32_t>(desc.AdapterLuid.LowPart);
      const bool match = luid ? adapter_luid == *luid
                              : desc.VendorId == vendor && desc.DeviceId == device;
      if (match) {
        selected = adapter;
        ++matches;
      }
    }
    char text[160];
    if (luid)
      snprintf(text, sizeof(text), "DirectX adapter matched by ORT LUID 0x%016llX",
               static_cast<unsigned long long>(*luid));
    else
      snprintf(text, sizeof(text),
               "ORT exposes no LUID; DirectX adapter matched by PCI id %04X:%04X",
               vendor, device);
    log(text);
    if (matches != 1)
      throw std::runtime_error("Expected exactly one DXGI adapter for the ORT device, found " +
                               std::to_string(matches));
    return selected;
  }

  void CreateDevice(const Log& log) {
    const auto adapter = FindAdapter(log);
    Check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0,
                            IID_PPV_ARGS(&device_)),
          "D3D12CreateDevice");
    D3D12_COMMAND_QUEUE_DESC queue_desc{};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    Check(device_->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue_)),
          "CreateCommandQueue");
    slots_.resize(kSlots);
    for (Slot& slot : slots_) {
      Check(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE,
                                            IID_PPV_ARGS(&slot.allocator)),
            "CreateCommandAllocator");
      Check(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE,
                                       slot.allocator.Get(), nullptr,
                                       IID_PPV_ARGS(&slot.list)),
            "CreateCommandList");
      Check(slot.list->Close(), "Close command list");
    }
    Check(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE,
                               IID_PPV_ARGS(&retire_fence_)),
          "CreateFence");
    retire_event_ = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    wait_event_ = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!retire_event_ || !wait_event_)
      throw std::runtime_error("CreateEvent failed");
  }

  // Graphics interop is optional for a non-CIG device; a failure is logged and
  // the following importer calls decide whether sharing works at all.
  void InitInterop(const Log& log) {
    OrtGraphicsInteropConfig config{};
    config.version = ORT_API_VERSION;
    config.graphics_api = ORT_GRAPHICS_API_D3D12;
    config.command_queue = nullptr;
    config.additional_options = nullptr;
    OrtStatus* status = interop_.InitGraphicsInteropForEpDevice(ep_device_, &config);
    if (status) {
      log(std::string("InitGraphicsInteropForEpDevice failed, continuing: ") +
          Ort::GetApi().GetErrorMessage(status));
      Ort::GetApi().ReleaseStatus(status);
    } else {
      interop_active_ = true;
    }
  }

  void CreateSharedFence() {
    Check(device_->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence_)),
          "CreateFence shared");
    Check(device_->CreateSharedHandle(fence_.Get(), nullptr, GENERIC_ALL, nullptr,
                                      &fence_handle_),
          "CreateSharedHandle fence");
    Ort::ThrowOnError(
        interop_.CreateExternalResourceImporterForDevice(ep_device_, &fence_importer_));
    OrtExternalSemaphoreDescriptor desc{};
    desc.version = ORT_API_VERSION;
    desc.type = ORT_EXTERNAL_SEMAPHORE_D3D12_FENCE;
    desc.native_handle = fence_handle_;
    Ort::ThrowOnError(interop_.ImportSemaphore(fence_importer_, &desc, &semaphore_));
  }

  Buffer CreateBuffer(size_t size, D3D12_HEAP_TYPE heap,
                      D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags,
                      D3D12_HEAP_FLAGS heap_flags) {
    D3D12_HEAP_PROPERTIES props{};
    props.Type = heap;
    props.CreationNodeMask = 1;
    props.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    Buffer buffer;
    buffer.size = size;
    buffer.state = state;
    Check(device_->CreateCommittedResource(&props, heap_flags, &desc, state,
                                           nullptr, IID_PPV_ARGS(&buffer.resource)),
          "CreateCommittedResource");
    return buffer;
  }

  Ort::Value ImportTensor(Buffer& buffer, const std::vector<int64_t>& shape) {
    HANDLE handle = nullptr;
    Check(device_->CreateSharedHandle(buffer.resource.Get(), nullptr, GENERIC_ALL,
                                      nullptr, &handle),
          "CreateSharedHandle tensor");
    OrtExternalMemoryDescriptor memory_desc{};
    memory_desc.version = ORT_API_VERSION;
    memory_desc.handle_type = ORT_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
    memory_desc.native_handle = handle;
    memory_desc.size_bytes = buffer.size;
    memory_desc.offset_bytes = 0;
    OrtExternalMemoryHandle* memory = nullptr;
    if (OrtStatus* status = interop_.ImportMemory(tensor_importer_, &memory_desc, &memory)) {
      CloseHandle(handle);
      Ort::ThrowOnError(status);
    }
    OrtExternalTensorDescriptor tensor_desc{};
    tensor_desc.version = ORT_API_VERSION;
    tensor_desc.element_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    tensor_desc.shape = shape.data();
    tensor_desc.rank = shape.size();
    tensor_desc.offset_bytes = 0;
    OrtValue* tensor = nullptr;
    if (OrtStatus* status = interop_.CreateTensorFromMemory(tensor_importer_, memory,
                                                            &tensor_desc, &tensor)) {
      interop_.ReleaseExternalMemoryHandle(memory);
      CloseHandle(handle);
      Ort::ThrowOnError(status);
    }
    imported_memory_.push_back({handle, memory});
    return Ort::Value(tensor);
  }

  void CreateBuffers() {
    Ort::ThrowOnError(
        interop_.CreateExternalResourceImporterForDevice(ep_device_, &tensor_importer_));
    bool can_import = false;
    Ort::ThrowOnError(interop_.CanImportMemory(
        tensor_importer_, ORT_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE, &can_import));
    if (!can_import)
      throw std::runtime_error("The execution provider cannot import D3D12 resources");

    const size_t bytes = total_elements_ * sizeof(float);
    const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const auto common = D3D12_RESOURCE_STATE_COMMON;
    hidden_ = CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, common, uav,
                           D3D12_HEAP_FLAG_SHARED);
    noise_ = CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, common, uav,
                          D3D12_HEAP_FLAG_SHARED);
    latent_ = CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, common, uav,
                           D3D12_HEAP_FLAG_SHARED);
    const size_t bn_bytes = params_.bn_mean.size() * sizeof(float);
    bn_mean_ = CreateBuffer(bn_bytes, D3D12_HEAP_TYPE_DEFAULT, common, uav,
                            D3D12_HEAP_FLAG_NONE);
    bn_std_ = CreateBuffer(bn_bytes, D3D12_HEAP_TYPE_DEFAULT, common, uav,
                           D3D12_HEAP_FLAG_NONE);
    for (Slot& slot : slots_)
      slot.upload = CreateBuffer(bytes, D3D12_HEAP_TYPE_UPLOAD,
                                 D3D12_RESOURCE_STATE_GENERIC_READ,
                                 D3D12_RESOURCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE);

    const int64_t batch = params_.batch;
    hidden_tensor_ = ImportTensor(
        hidden_, {batch, params_.grid_height * params_.grid_width, params_.channels});
    noise_tensor_ = ImportTensor(
        noise_, {batch, params_.grid_height * params_.grid_width, params_.channels});
    latent_tensor_ = ImportTensor(
        latent_, {batch, params_.channels / 4, params_.grid_height * 2,
                  params_.grid_width * 2});
    if (HasRgb()) {
      const size_t floats = static_cast<size_t>(batch) * 3 *
                            static_cast<size_t>(params_.image_height) *
                            static_cast<size_t>(params_.image_width);
      sample_ = CreateBuffer(floats * sizeof(float), D3D12_HEAP_TYPE_DEFAULT, common, uav,
                             D3D12_HEAP_FLAG_SHARED);
      sample_tensor_ = ImportTensor(
          sample_, {batch, 3, params_.image_height, params_.image_width});
      rgb_ = CreateBuffer(floats, D3D12_HEAP_TYPE_DEFAULT, common, uav, D3D12_HEAP_FLAG_NONE);
      rgb_readback_ = CreateBuffer(floats, D3D12_HEAP_TYPE_READBACK,
                                   D3D12_RESOURCE_STATE_COPY_DEST,
                                   D3D12_RESOURCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE);
      flag_ = CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_DEFAULT, common, uav,
                           D3D12_HEAP_FLAG_NONE);
      flag_readback_ = CreateBuffer(sizeof(uint32_t), D3D12_HEAP_TYPE_READBACK,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE);
    }
    if (params_.with_embeddings) {
      const size_t one = static_cast<size_t>(params_.sequence_length) *
                         static_cast<size_t>(params_.embed_dim) * sizeof(float);
      text_embed_ = CreateBuffer(one, D3D12_HEAP_TYPE_DEFAULT, common, uav,
                                 D3D12_HEAP_FLAG_SHARED);
      embeddings_ = CreateBuffer(one * static_cast<size_t>(batch),
                                 D3D12_HEAP_TYPE_DEFAULT, common, uav,
                                 D3D12_HEAP_FLAG_SHARED);
      text_embed_tensor_ = ImportTensor(
          text_embed_, {1, params_.sequence_length, params_.embed_dim});
      embeddings_tensor_ = ImportTensor(
          embeddings_, {batch, params_.sequence_length, params_.embed_dim});
    }
  }

  ComPtr<ID3D12RootSignature> CreateSignature(const D3D12_ROOT_PARAMETER* params,
                                              UINT count) {
    D3D12_ROOT_SIGNATURE_DESC desc{};
    desc.NumParameters = count;
    desc.pParameters = params;
    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> errors;
    Check(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob,
                                      &errors),
          "D3D12SerializeRootSignature");
    ComPtr<ID3D12RootSignature> signature;
    Check(device_->CreateRootSignature(0, blob->GetBufferPointer(),
                                       blob->GetBufferSize(), IID_PPV_ARGS(&signature)),
          "CreateRootSignature");
    return signature;
  }

  ComPtr<ID3D12PipelineState> CreatePipeline(const char* source,
                                             ID3D12RootSignature* signature,
                                             const char* name) {
    ComPtr<ID3DBlob> bytecode;
    ComPtr<ID3DBlob> errors;
    const HRESULT result = D3DCompile(source, strlen(source), nullptr, nullptr, nullptr,
                                      "main", "cs_5_0", D3DCOMPILE_ENABLE_STRICTNESS, 0,
                                      &bytecode, &errors);
    if (FAILED(result)) {
      std::string message = std::string("D3DCompile failed for ") + name;
      if (errors)
        message.append(": ").append(static_cast<const char*>(errors->GetBufferPointer()),
                                    errors->GetBufferSize());
      throw std::runtime_error(message);
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = signature;
    desc.CS.pShaderBytecode = bytecode->GetBufferPointer();
    desc.CS.BytecodeLength = bytecode->GetBufferSize();
    ComPtr<ID3D12PipelineState> pipeline;
    Check(device_->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pipeline)), name);
    return pipeline;
  }

  void CreatePipelines() {
    static const char* const kEuler = R"(
cbuffer PushConstants : register(b0) {
    float t_curr;
    float t_next;
    uint total_elements;
};
RWStructuredBuffer<float> hidden_states : register(u0);
StructuredBuffer<float> transformer_output : register(t0);

[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint idx = dispatchThreadID.x;
    if (idx >= total_elements) return;
    float dt = t_next - t_curr;
    hidden_states[idx] += dt * transformer_output[idx];
}
)";
    // Same math as DIN-Deploy; image_elements indexes one image of a batch.
    static const char* const kPostprocess = R"(
cbuffer PushConstants : register(b0) {
    uint C;
    uint I;
    uint J;
    uint pi;
    uint pj;
    uint total_elements;
    uint image_elements;
};
StructuredBuffer<float> input_data : register(t0);
RWStructuredBuffer<float> output_data : register(u0);
StructuredBuffer<float> bn_mean : register(t1);
StructuredBuffer<float> bn_std : register(t2);

[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint idx = dispatchThreadID.x;
    if (idx >= total_elements) return;

    uint image = idx / image_elements;
    uint local = idx % image_elements;

    uint H_out = I * pi;
    uint W_out = J * pj;

    uint c_out = local / (H_out * W_out);
    uint rem = local % (H_out * W_out);
    uint i_out = rem / W_out;
    uint j_out = rem % W_out;

    uint i = i_out / pi;
    uint p = i_out % pi;
    uint j = j_out / pj;
    uint q = j_out % pj;
    uint in_c = c_out * pi * pj + p * pj + q;
    uint hw = i * J + j;

    output_data[idx] = input_data[image * image_elements + hw * C + in_c] * bn_std[in_c] + bn_mean[in_c];
}
)";
    // Planar float [-1, 1] -> packed 8-bit RGB. One thread writes one 32-bit word
    // (four bytes); image_elements is a multiple of four, so a word never spans images.
    static const char* const kRgb = R"(
cbuffer PushConstants : register(b0) {
    uint total_words;
    uint image_bytes;
    uint plane;
};
StructuredBuffer<float> sample_data : register(t0);
RWStructuredBuffer<uint> rgb : register(u0);
RWStructuredBuffer<uint> non_finite : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint word = dispatchThreadID.x;
    if (word >= total_words) return;

    uint packed = 0;
    [unroll]
    for (uint k = 0; k < 4; ++k) {
        uint byte_index = word * 4 + k;
        uint image = byte_index / image_bytes;
        uint local = byte_index - image * image_bytes;
        uint pixel = local / 3;
        uint c = local - pixel * 3;
        float value = sample_data[image * 3 * plane + c * plane + pixel];
        if (!isfinite(value)) {
            InterlockedOr(non_finite[0], 1);
            value = 0.0f;
        }
        float scaled = saturate(value * 0.5f + 0.5f) * 255.0f;
        packed |= (uint(round(scaled)) & 0xFF) << (8 * k);
    }
    rgb[word] = packed;
}
)";
    D3D12_ROOT_PARAMETER euler[3]{};
    euler[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    euler[0].Constants.Num32BitValues = 3;
    euler[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    euler[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    euler_signature_ = CreateSignature(euler, 3);
    euler_pipeline_ = CreatePipeline(kEuler, euler_signature_.Get(), "Euler pipeline");

    D3D12_ROOT_PARAMETER post[5]{};
    post[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    post[0].Constants.Num32BitValues = 7;
    post[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    post[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    post[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    post[3].Descriptor.ShaderRegister = 1;
    post[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    post[4].Descriptor.ShaderRegister = 2;
    post_signature_ = CreateSignature(post, 5);
    post_pipeline_ = CreatePipeline(kPostprocess, post_signature_.Get(), "Postprocess pipeline");
    if (HasRgb()) {
      D3D12_ROOT_PARAMETER rgb[4]{};
      rgb[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
      rgb[0].Constants.Num32BitValues = 3;
      rgb[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
      rgb[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
      rgb[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
      rgb[3].Descriptor.ShaderRegister = 1;
      rgb_signature_ = CreateSignature(rgb, 4);
      rgb_pipeline_ = CreatePipeline(kRgb, rgb_signature_.Get(), "RGB conversion pipeline");
    }
  }

  void UploadBatchNorm() {
    Begin();
    RecordUpload(bn_mean_, params_.bn_mean.data(),
                 params_.bn_mean.size() * sizeof(float));
    RecordUpload(bn_std_, params_.bn_std.data(),
                 params_.bn_std.size() * sizeof(float));
    const uint64_t value = Execute();
    WaitRetire(value);
  }

  // Command list recording, one ring slot at a time.
  void Begin() {
    if (active_) throw std::runtime_error("D3D12 recording is already active");
    Slot& slot = slots_[next_slot_];
    next_slot_ = (next_slot_ + 1) % slots_.size();
    WaitRetire(slot.retire_value);
    slot.upload_offset = 0;
    Check(slot.allocator->Reset(), "Reset allocator");
    Check(slot.list->Reset(slot.allocator.Get(), nullptr), "Reset list");
    active_ = &slot;
    list_ = slot.list;
  }

  uint64_t Execute() {
    Check(list_->Close(), "Close list");
    ID3D12CommandList* lists[] = {list_.Get()};
    queue_->ExecuteCommandLists(1, lists);
    const uint64_t value = ++retire_value_;
    Check(queue_->Signal(retire_fence_.Get(), value), "Signal retire fence");
    active_->retire_value = value;
    active_ = nullptr;
    list_.Reset();
    return value;
  }

  uint64_t SignalD3d12() {
    const uint64_t value = ++fence_value_;
    Check(queue_->Signal(fence_.Get(), value), "D3D12 Signal");
    return value;
  }

  void WaitOrt(uint64_t value) {
    Ort::ThrowOnError(
        interop_.WaitSemaphore(fence_importer_, semaphore_, stream_, value));
  }

  void WaitRetire(uint64_t value) {
    if (value == 0 || retire_fence_->GetCompletedValue() >= value) return;
    Check(retire_fence_->SetEventOnCompletion(value, retire_event_),
          "SetEventOnCompletion");
    WaitForSingleObject(retire_event_, INFINITE);
  }

  void RecordUpload(Buffer& destination, const void* data, size_t size) {
    if (size > destination.size)
      throw std::runtime_error("D3D12 upload exceeds the destination buffer");
    const size_t offset = active_->upload_offset;
    const size_t next = (offset + size + 255) / 256 * 256;
    if (next > active_->upload.size)
      throw std::runtime_error("D3D12 upload slot is too small");
    void* mapped = nullptr;
    Check(active_->upload.resource->Map(0, nullptr, &mapped), "Map upload buffer");
    memcpy(static_cast<unsigned char*>(mapped) + offset, data, size);
    active_->upload.resource->Unmap(0, nullptr);
    active_->upload_offset = next;
    Transition(destination, D3D12_RESOURCE_STATE_COPY_DEST);
    list_->CopyBufferRegion(destination.resource.Get(), 0,
                            active_->upload.resource.Get(), offset, size);
    Transition(destination, D3D12_RESOURCE_STATE_COMMON);
  }

  void Transition(Buffer& buffer, D3D12_RESOURCE_STATES state) {
    if (buffer.state == state) return;
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = buffer.resource.Get();
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = buffer.state;
    barrier.Transition.StateAfter = state;
    list_->ResourceBarrier(1, &barrier);
    buffer.state = state;
  }

  void UavBarrier(Buffer& buffer) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = buffer.resource.Get();
    list_->ResourceBarrier(1, &barrier);
  }

  const OrtInteropApi& interop_;
  Ort::ConstEpDevice ep_device_;
  Ort::SyncStream& stream_;
  SamplerParams params_;
  size_t image_elements_;
  size_t total_elements_;
  bool interop_active_ = false;

  ComPtr<ID3D12Device> device_;
  ComPtr<ID3D12CommandQueue> queue_;
  ComPtr<ID3D12GraphicsCommandList> list_;
  std::vector<Slot> slots_;
  size_t next_slot_ = 0;
  Slot* active_ = nullptr;
  ComPtr<ID3D12Fence> retire_fence_;
  HANDLE retire_event_ = nullptr;
  HANDLE wait_event_ = nullptr;
  uint64_t retire_value_ = 0;

  ComPtr<ID3D12Fence> fence_;
  HANDLE fence_handle_ = nullptr;
  OrtExternalResourceImporter* fence_importer_ = nullptr;
  OrtExternalSemaphoreHandle* semaphore_ = nullptr;
  uint64_t fence_value_ = 0;

  OrtExternalResourceImporter* tensor_importer_ = nullptr;
  std::vector<ImportedMemory> imported_memory_;
  Buffer hidden_, noise_, latent_, bn_mean_, bn_std_;
  Buffer text_embed_, embeddings_;
  Buffer sample_, rgb_, rgb_readback_, flag_, flag_readback_;
  Ort::Value hidden_tensor_{nullptr};
  Ort::Value noise_tensor_{nullptr};
  Ort::Value latent_tensor_{nullptr};
  Ort::Value text_embed_tensor_{nullptr};
  Ort::Value embeddings_tensor_{nullptr};
  Ort::Value sample_tensor_{nullptr};

  ComPtr<ID3D12RootSignature> euler_signature_;
  ComPtr<ID3D12PipelineState> euler_pipeline_;
  ComPtr<ID3D12RootSignature> post_signature_;
  ComPtr<ID3D12PipelineState> post_pipeline_;
  ComPtr<ID3D12RootSignature> rgb_signature_;
  ComPtr<ID3D12PipelineState> rgb_pipeline_;
};

}  // namespace cil::IHV::infer::dx
