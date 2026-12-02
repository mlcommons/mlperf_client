// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN

// Port of https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXLMCommon/SwitchLayers.swift
// (inference subset: SwitchGLU with sorted gather for long inputs).

private func gatherSort(x: MLXArray, indices: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
    let m = indices.dim(-1)
    let indices = indices.flattened()
    let order = argSort(indices)
    let inverseOrder = argSort(order)

    return (
        x.flattened(start: 0, end: -3)[order.floorDivide(m)],
        indices[order],
        inverseOrder
    )
}

private func scatterUnsort(x: MLXArray, invOrder: MLXArray, shape: [Int]) -> MLXArray {
    unflatten(x[invOrder], axis: 0, shape: shape)
}

final class SwitchGLU: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    init(inputDims: Int, hiddenDims: Int, numExperts: Int) {
        _gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts)
        _upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts)
        _downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var x = expandedDimensions(x, axes: [-2, -3])

        let doSort = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort {
            (x, idx, inverseOrder) = gatherSort(x: x, indices: indices)
        }

        let xUp = upProj(x, idx, sortedIndices: doSort)
        let xGate = gateProj(x, idx, sortedIndices: doSort)
        x = downProj(silu(xGate) * xUp, idx, sortedIndices: doSort)

        if doSort {
            x = scatterUnsort(x: x, invOrder: inverseOrder, shape: indices.shape)
        }
        return x.squeezed(axis: -2)
    }
}

class SwitchLinear: Module, Quantizable {
    @ParameterInfo(key: "weight") var weight: MLXArray

    let inputDims: Int
    let outputDims: Int
    let numExperts: Int

    init(inputDims: Int, outputDims: Int, numExperts: Int) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts
        // Placeholder; the checkpoint always overwrites it.
        _weight.wrappedValue = MLXArray.zeros([numExperts, outputDims, inputDims])
        super.init()
    }

    init(inputDims: Int, outputDims: Int, numExperts: Int, weight: MLXArray) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts
        _weight.wrappedValue = weight
        super.init()
    }

    func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool) -> MLXArray {
        gatherMM(x, weight.swappedAxes(-1, -2), rhsIndices: indices, sortedIndices: sortedIndices)
    }

    func toQuantized(groupSize: Int, bits: Int, mode: QuantizationMode) -> Module {
        QuantizedSwitchLinear(self, groupSize: groupSize, bits: bits, mode: mode)
    }
}

final class QuantizedSwitchLinear: SwitchLinear, Quantized {
    @ParameterInfo(key: "scales") var scales: MLXArray
    @ParameterInfo(key: "biases") var biases: MLXArray?

    let groupSize: Int
    let bits: Int
    let mode: QuantizationMode

    init(_ other: SwitchLinear, groupSize: Int, bits: Int, mode: QuantizationMode) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode

        let (quantizedWeight, scales, biases) = MLX.quantized(
            other.weight, groupSize: groupSize, bits: bits, mode: mode)
        _scales.wrappedValue = scales
        _biases.wrappedValue = biases

        super.init(
            inputDims: other.inputDims, outputDims: other.outputDims,
            numExperts: other.numExperts, weight: quantizedWeight)
        freeze()
    }

    override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool)
        -> MLXArray
    {
        gatherQuantizedMM(
            x, weight, scales: scales, biases: biases, rhsIndices: indices, transpose: true,
            groupSize: groupSize, bits: bits, mode: mode, sortedIndices: sortedIndices)
    }
}
