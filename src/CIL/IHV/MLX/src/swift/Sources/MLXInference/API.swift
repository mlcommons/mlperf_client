import Cmlx
import Foundation
import MLX
import Metal


@_cdecl("llm_clear_cache")
public func llm_clear_cache() {
    GPU.clearCache()
}

@_cdecl("llm_create")
public func llm_create(
    _ configPath: UnsafePointer<CChar>?,
    _ weightsDir: UnsafePointer<CChar>?,
    _ modelName: UnsafePointer<CChar>?,
    _ deviceType: UnsafePointer<CChar>?) -> UnsafeMutableRawPointer? {

    guard let configPath = configPath else {
        print("Error: configPath was nil")
        return nil
    }
    guard let weightsDir = weightsDir else {
        print("Error: weightsDir was nil")
        return nil
    }
    guard let modelName = modelName else {
        print("Error: modelName was nil")
        return nil
    }
    guard let deviceType = deviceType else {
        print("Error: DeviceType was nil")
        return nil
    }

    do {
        let deviceTypeString = String(cString: deviceType)
        if (deviceTypeString == "CPU") {
            Device.setDefault(device: Device(DeviceType.cpu))
        }
        else {
            Device.setDefault(device: Device(DeviceType.gpu))
        }
        let configPathStr = String(cString: configPath)
        let weightsDirStr = String(cString: weightsDir)
        let url = URL(fileURLWithPath: configPathStr)

        let data = try Data(contentsOf: url)

        let name = String(cString: modelName).lowercased()
        if name == "llama2" || name == "llama3" {
            let config = try JSONDecoder().decode(LlamaConfiguration.self, from: data)
            let model = LlamaModel(config)
            let baseConfig = try JSONDecoder().decode(BaseConfiguration.self, from: data)

            try loadWeights(modelDirectory: URL(fileURLWithPath: weightsDirStr), model: model, quantization: baseConfig.quantization)

            return Unmanaged.passRetained(model).toOpaque()
        }
        else if name == "phi3.5" || name == "phi4" {
            let config = try JSONDecoder().decode(Phi3Configuration.self, from: data)
            let model = Phi3Model(config)
            let baseConfig = try JSONDecoder().decode(BaseConfiguration.self, from: data)

            try loadWeights(modelDirectory: URL(fileURLWithPath: weightsDirStr), model: model, quantization: baseConfig.quantization)

            return Unmanaged.passRetained(model).toOpaque()
        }
        else if name == "qwen3" {
            let config = try JSONDecoder().decode(Qwen3Configuration.self, from: data)
            let model = Qwen3Model(config)
            let baseConfig = try JSONDecoder().decode(BaseConfiguration.self, from: data)

            try loadWeights(modelDirectory: URL(fileURLWithPath: weightsDirStr), model: model, quantization: baseConfig.quantization)

            return Unmanaged.passRetained(model).toOpaque()
        }
        else if name == "qwen3_vl" || name == "qwen3_5" {
            let model: VisionLanguageModel
            if name == "qwen3_vl" {
                model = Qwen3VL(try JSONDecoder().decode(Qwen3VLConfiguration.self, from: data))
            } else {
                model = Qwen35(try JSONDecoder().decode(Qwen35Configuration.self, from: data))
            }
            let baseConfig = try JSONDecoder().decode(BaseConfiguration.self, from: data)
            let processorURL = URL(fileURLWithPath: weightsDirStr)
                .appendingPathComponent("preprocessor_config.json")
            if let processorData = try? Data(contentsOf: processorURL) {
                let processor = try JSONDecoder().decode(
                    Qwen3VLProcessorConfiguration.self, from: processorData)
                if let model = model as? Qwen3VL { model.processorConfig = processor }
                if let model = model as? Qwen35 { model.processorConfig = processor }
            }

            try loadWeights(modelDirectory: URL(fileURLWithPath: weightsDirStr), model: model, quantization: baseConfig.quantization)

            return Unmanaged.passRetained(model as AnyObject).toOpaque()
        }
        else if name == "gemma4" {
            let model = Gemma4(try JSONDecoder().decode(Gemma4Configuration.self, from: data))
            let baseConfig = try JSONDecoder().decode(BaseConfiguration.self, from: data)
            let processorURL = URL(fileURLWithPath: weightsDirStr)
                .appendingPathComponent("processor_config.json")
            if let processorData = try? Data(contentsOf: processorURL) {
                model.processorConfig = try JSONDecoder().decode(
                    Gemma4ProcessorConfiguration.self, from: processorData)
            }

            try loadWeights(modelDirectory: URL(fileURLWithPath: weightsDirStr), model: model, quantization: baseConfig.quantization)

            return Unmanaged.passRetained(model as AnyObject).toOpaque()
        }
        else {
            print("Unsupported model: \(name)")
            return nil
        }
    }
    catch {
        print("Failed to create model", error)
        return nil
    }
}

@_cdecl("llm_create_kvcache")
public func llm_create_kvcache(_ llmPtr: UnsafeMutableRawPointer?, _ modelName: UnsafePointer<CChar>?) -> UnsafeMutableRawPointer? {
    guard
        let llmPtr = llmPtr,
        let modelName = modelName
    else {
        return nil
    }
    let model: LanguageModel
    let name = String(cString: modelName).lowercased()

    if name == "llama2" || name == "llama3" {
        model = Unmanaged<LlamaModel>.fromOpaque(llmPtr).takeUnretainedValue()
    }
    else if name == "phi3.5" || name == "phi4" {
        model = Unmanaged<Phi3Model>.fromOpaque(llmPtr).takeUnretainedValue()
    }
    else if name == "qwen3" {
        model = Unmanaged<Qwen3Model>.fromOpaque(llmPtr).takeUnretainedValue()
    }
    else if let vlm = visionLanguageModel(llmPtr, name) {
        model = vlm
    }
    else {
        return nil
    }
    let caches = model.newCache()

    let cachesArray = KVCacheArrayContainer(caches)

    return Unmanaged.passRetained(cachesArray).toOpaque()
}

@_cdecl("llm_predict")
public func llm_predict(
    _ llmPtr: UnsafeMutableRawPointer?,
    _ dataPtr: UnsafePointer<UInt32>?,
    _ length: Int,
    _ cachePtr: UnsafeMutableRawPointer?,
    _ modelName: UnsafePointer<CChar>?,
    _ searchType: UnsafePointer<CChar>,
    _ prepare: Bool
) -> Int32
{
    guard
        let llmPtr = llmPtr,
        let dataPtr = dataPtr,
        let cachePtr = cachePtr,
        let modelName = modelName
    else {
        return -1
    }
    let name = String(cString: modelName).lowercased()
    var logitsMLX: MLXArray
    
    let cachesArray = Unmanaged<KVCacheArrayContainer>.fromOpaque(cachePtr).takeUnretainedValue()
    let caches = cachesArray.caches

    let inputArray = Array(UnsafeBufferPointer(start: dataPtr, count: length))
    var inputMLX = MLXArray(inputArray, [1, length])

    if name == "llama2" || name == "llama3" {
        let model = Unmanaged<LlamaModel>.fromOpaque(llmPtr).takeUnretainedValue()
        if prepare {
            do {
                inputMLX = try model.prepare(inputMLX, cache: caches, windowSize: 512)
            }
            catch {
                return -1
            }
        }
        logitsMLX = model.callAsFunction(inputMLX, cache: caches)
    }
    else if name == "phi3.5" || name == "phi4" {
        let model = Unmanaged<Phi3Model>.fromOpaque(llmPtr).takeUnretainedValue()
        if prepare {
            do {
                inputMLX = try model.prepare(inputMLX, cache: caches, windowSize: 512)
            }
            catch {
                return -1
            }
        }
        logitsMLX = model.callAsFunction(inputMLX, cache: caches)
    }
    else if name == "qwen3" {
        let model = Unmanaged<Qwen3Model>.fromOpaque(llmPtr).takeUnretainedValue()
        if prepare {
            do {
                inputMLX = try model.prepare(inputMLX, cache: caches, windowSize: 512)
            }
            catch {
                return -1
            }
        }
        logitsMLX = model.callAsFunction(inputMLX, cache: caches)
    }
    else if let model = visionLanguageModel(llmPtr, name) {
        if prepare {
            do {
                inputMLX = try model.prepare(inputMLX, cache: caches, windowSize: 512)
            }
            catch {
                return -1
            }
        }
        logitsMLX = model.callAsFunction(inputMLX, cache: caches)
    }
    else {
        return -1
    }

    return nextToken(logitsMLX, searchType: searchType)
}

private func visionLanguageModel(_ llmPtr: UnsafeMutableRawPointer, _ name: String)
    -> VisionLanguageModel?
{
    switch name {
    case "qwen3_vl": return Unmanaged<Qwen3VL>.fromOpaque(llmPtr).takeUnretainedValue()
    case "qwen3_5": return Unmanaged<Qwen35>.fromOpaque(llmPtr).takeUnretainedValue()
    case "gemma4": return Unmanaged<Gemma4>.fromOpaque(llmPtr).takeUnretainedValue()
    default: return nil
    }
}

private func nextToken(_ logits: MLXArray, searchType: UnsafePointer<CChar>) -> Int32 {
    var nextToken: Int32 = -1
    let swiftStringSearchType = String(cString: searchType)
    if (swiftStringSearchType == "greedy") {
        let predictions = logits[0..., -1, 0...].argMax(axis: 1)
        nextToken = predictions.item()
    }

    return nextToken
}

@_cdecl("vlm_encode_image")
public func vlm_encode_image(
    _ llmPtr: UnsafeMutableRawPointer?,
    _ modelName: UnsafePointer<CChar>?,
    _ rgb: UnsafePointer<UInt8>?,
    _ width: Int32,
    _ height: Int32,
    _ tokenCount: UnsafeMutablePointer<Int32>?
) -> UnsafeMutableRawPointer? {
    guard
        let llmPtr = llmPtr,
        let modelName = modelName,
        let rgb = rgb,
        let model = visionLanguageModel(llmPtr, String(cString: modelName).lowercased())
    else {
        return nil
    }
    let embedding: ImageEmbedding
    do {
        embedding = try model.encodeImage(rgb: rgb, width: Int(width), height: Int(height))
    } catch {
        print("Failed to encode image:", error.localizedDescription)
        return nil
    }
    tokenCount?.pointee = Int32(embedding.tokenCount)
    return Unmanaged.passRetained(embedding).toOpaque()
}

@_cdecl("vlm_free_image_embedding")
public func vlm_free_image_embedding(_ embeddingPtr: UnsafeMutableRawPointer?) {
    guard let embeddingPtr = embeddingPtr else { return }
    Unmanaged<ImageEmbedding>.fromOpaque(embeddingPtr).release()
}

@_cdecl("vlm_predict")
public func vlm_predict(
    _ llmPtr: UnsafeMutableRawPointer?,
    _ dataPtr: UnsafePointer<UInt32>?,
    _ length: Int,
    _ cachePtr: UnsafeMutableRawPointer?,
    _ modelName: UnsafePointer<CChar>?,
    _ embeddings: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ offsets: UnsafePointer<Int>?,
    _ count: Int,
    _ searchType: UnsafePointer<CChar>
) -> Int32 {
    guard
        let llmPtr = llmPtr,
        let dataPtr = dataPtr,
        let cachePtr = cachePtr,
        let modelName = modelName,
        let embeddings = embeddings,
        let offsets = offsets,
        let model = visionLanguageModel(llmPtr, String(cString: modelName).lowercased())
    else {
        return -1
    }
    let caches = Unmanaged<KVCacheArrayContainer>.fromOpaque(cachePtr).takeUnretainedValue().caches

    var images: [(ImageEmbedding, Int)] = []
    for i in 0 ..< count {
        guard let embeddingPtr = embeddings[i] else { return -1 }
        let embedding = Unmanaged<ImageEmbedding>.fromOpaque(embeddingPtr)
            .takeUnretainedValue()
        guard offsets[i] + embedding.tokenCount <= length else { return -1 }
        images.append((embedding, offsets[i]))
    }

    let inputArray = Array(UnsafeBufferPointer(start: dataPtr, count: length))
    let logits = model.prefill(MLXArray(inputArray, [1, length]), images: images, cache: caches)
    return nextToken(logits, searchType: searchType)
}

@_cdecl("llm_free_model")
public func llm_free_model(_ llmPtr: UnsafeMutableRawPointer?, _ modelName: UnsafePointer<CChar>?) {
    guard
        let llmPtr = llmPtr,
        let modelName = modelName
    else {
        return
    }
    let name = String(cString: modelName).lowercased()
    if name == "llama2" || name == "llama3" {
        Unmanaged<LlamaModel>.fromOpaque(llmPtr).release()
    }
    else if name == "phi3.5" || name == "phi4" {
        Unmanaged<Phi3Model>.fromOpaque(llmPtr).release()
    }
    else if name == "qwen3" {
        Unmanaged<Qwen3Model>.fromOpaque(llmPtr).release()
    }
    else if name == "qwen3_vl" {
        Unmanaged<Qwen3VL>.fromOpaque(llmPtr).release()
    }
    else if name == "qwen3_5" {
        Unmanaged<Qwen35>.fromOpaque(llmPtr).release()
    }
    else if name == "gemma4" {
        Unmanaged<Gemma4>.fromOpaque(llmPtr).release()
    }
}

@_cdecl("llm_free_kvcache")
public func llm_free_kvcache(_ cachesPtr: UnsafeMutableRawPointer?) {
    guard 
        let cachesPtr = cachesPtr
    else {
        return
    }

    Unmanaged<KVCacheArrayContainer>.fromOpaque(cachesPtr).release()
}

@_cdecl("llm_free_logits")
public func llm_free_logits(_ ptr: UnsafePointer<Float>?) {
    guard let ptr = ptr else { return }

    ptr.withMemoryRebound(to: Float.self, capacity: 1) {
        UnsafeMutablePointer(mutating: $0).deallocate()
    }
}

@_cdecl("llm_get_gpu_name")
public func llm_get_gpu_name() -> UnsafeMutablePointer<CChar>? {
    guard let device = MTLCreateSystemDefaultDevice() else {
        return nil
    }

    return strdup(device.name)
}

@_cdecl("llm_free_string")
public func llm_free_string(_ ptr: UnsafeMutablePointer<CChar>?) {
    guard let ptr = ptr else { return }
    free(ptr)
}