// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

/// Load model weights.
///
/// This function loads all `safetensor` files in the given `modelDirectory`,
/// calls ``LanguageModel/sanitize(weights:)``, applies optional quantization, and
/// updates the model with the weights.
public func loadWeights(
    modelDirectory: URL, model: LanguageModel, quantization: BaseConfiguration.Quantization? = nil
) throws {
    // load the weights
    var weights = [String: MLXArray]()
    let enumerator = FileManager.default.enumerator(
        at: modelDirectory, includingPropertiesForKeys: nil)!

    for case let url as URL in enumerator {
        if url.pathExtension == "safetensors" {
            let w = try loadArrays(url: url)
            for (key, value) in w {
                weights[key] = value
            }
        }
    }

    // per-model cleanup
    weights = (model as? VisionLanguageModel)?.sanitize(weights: weights)
        ?? model.sanitize(weights: weights)

    // quantize if needed; bits come from the packed shapes since layers may
    // override the global setting (e.g. 8-bit MoE routers)
    if let quantization {
        let groupSize = quantization.groupSize
        quantize(model: model) { path, module in
            guard let scales = weights["\(path).scales"], let weight = weights["\(path).weight"]
            else { return nil }
            let bits = weight.dim(-1) * 32 / (scales.dim(-1) * groupSize)
            return (groupSize, bits, .affine)
        }
    }

    // apply the loaded weights
    let parameters = ModuleParameters.unflattened(weights)
    try model.update(parameters: parameters, verify: [.all])

    eval(model)
}