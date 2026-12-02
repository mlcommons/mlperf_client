// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXFast
import MLXNN

// Port of https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXVLM/Models/Qwen35.swift
// and Libraries/MLXLMCommon/GatedDelta.swift (dense and MoE models; the harness does the processing).

// MARK: - Configuration

public struct Qwen35Configuration: Decodable, Sendable {

    public struct RoPEParameters: Decodable, Sendable {
        public let mropeSection: [Int]?
        public let ropeTheta: Float?
        public let partialRotaryFactor: Float?

        enum CodingKeys: String, CodingKey {
            case mropeSection = "mrope_section"
            case ropeTheta = "rope_theta"
            case partialRotaryFactor = "partial_rotary_factor"
        }
    }

    public struct TextConfiguration: Decodable, Sendable {
        public let hiddenSize: Int
        public let hiddenLayers: Int
        public let intermediateSize: Int
        public let attentionHeads: Int
        public let kvHeads: Int
        public let linearNumValueHeads: Int
        public let linearNumKeyHeads: Int
        public let linearKeyHeadDim: Int
        public let linearValueHeadDim: Int
        public let linearConvKernelDim: Int
        public let rmsNormEps: Float
        public let vocabularySize: Int
        public let tieWordEmbeddings: Bool
        public let attentionBias: Bool
        public let headDim: Int
        public let fullAttentionInterval: Int
        public let numExperts: Int
        public let numExpertsPerTok: Int
        public let moeIntermediateSize: Int
        public let sharedExpertIntermediateSize: Int
        public let normTopkProb: Bool
        public let mropeSection: [Int]
        public let ropeTheta: Float
        public let partialRotaryFactor: Float

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case hiddenLayers = "num_hidden_layers"
            case intermediateSize = "intermediate_size"
            case attentionHeads = "num_attention_heads"
            case kvHeads = "num_key_value_heads"
            case linearNumValueHeads = "linear_num_value_heads"
            case linearNumKeyHeads = "linear_num_key_heads"
            case linearKeyHeadDim = "linear_key_head_dim"
            case linearValueHeadDim = "linear_value_head_dim"
            case linearConvKernelDim = "linear_conv_kernel_dim"
            case rmsNormEps = "rms_norm_eps"
            case vocabularySize = "vocab_size"
            case tieWordEmbeddings = "tie_word_embeddings"
            case attentionBias = "attention_bias"
            case headDim = "head_dim"
            case fullAttentionInterval = "full_attention_interval"
            case numExperts = "num_experts"
            case numExpertsPerTok = "num_experts_per_tok"
            case moeIntermediateSize = "moe_intermediate_size"
            case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
            case normTopkProb = "norm_topk_prob"
            case ropeParameters = "rope_parameters"
            case ropeTheta = "rope_theta"
            case partialRotaryFactor = "partial_rotary_factor"
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
            hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
            intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 0
            attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
            kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? attentionHeads
            linearNumValueHeads = try c.decode(Int.self, forKey: .linearNumValueHeads)
            linearNumKeyHeads = try c.decode(Int.self, forKey: .linearNumKeyHeads)
            linearKeyHeadDim = try c.decode(Int.self, forKey: .linearKeyHeadDim)
            linearValueHeadDim = try c.decode(Int.self, forKey: .linearValueHeadDim)
            linearConvKernelDim = try c.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
            rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
            vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
            tieWordEmbeddings =
                try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
            attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
            headDim =
                try c.decodeIfPresent(Int.self, forKey: .headDim) ?? hiddenSize / attentionHeads
            fullAttentionInterval =
                try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
            numExperts = try c.decodeIfPresent(Int.self, forKey: .numExperts) ?? 0
            numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 0
            moeIntermediateSize =
                try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 0
            sharedExpertIntermediateSize =
                try c.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize) ?? 0
            normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true

            let rope = try c.decodeIfPresent(RoPEParameters.self, forKey: .ropeParameters)
            mropeSection = rope?.mropeSection ?? [11, 11, 10]
            ropeTheta =
                try rope?.ropeTheta ?? c.decodeIfPresent(Float.self, forKey: .ropeTheta)
                ?? 100_000
            partialRotaryFactor =
                try rope?.partialRotaryFactor
                ?? c.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 0.25
        }
    }

    public let textConfiguration: TextConfiguration
    public let visionConfiguration: Qwen3VLConfiguration.VisionConfiguration

    enum CodingKeys: String, CodingKey {
        case textConfiguration = "text_config"
        case visionConfiguration = "vision_config"
    }
}

// MARK: - Gated delta rule

private let computeGatedDeltaG: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { aLog, a, dtBias in
    exp(-exp(aLog.asType(.float32)) * softplus(a + dtBias))
}

private func makeGatedDeltaKernel() -> MLXFast.MLXFastKernel? {
    let source = """
            auto n = thread_position_in_grid.z;
            auto b_idx = n / Hv;
            auto hv_idx = n % Hv;
            auto hk_idx = hv_idx / (Hv / Hk);
            constexpr int n_per_t = Dk / 32;

            auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
            auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

            auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
            y += b_idx * T * Hv * Dv + hv_idx * Dv;

            auto dk_idx = thread_position_in_threadgroup.x;
            auto dv_idx = thread_position_in_grid.y;

            auto g_ = g + b_idx * T * Hv;
            auto beta_ = beta + b_idx * T * Hv;

            auto i_state = state_in + (n * Dv + dv_idx) * Dk;
            auto o_state = state_out + (n * Dv + dv_idx) * Dk;

            float state[n_per_t];
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = static_cast<float>(i_state[s_idx]);
            }

            for (int t = 0; t < T; ++t) {
              float kv_mem = 0.0f;
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                float kv_compensation = 0.0f;
                for (int i = 0; i < n_per_t; ++i) {
                  auto s_idx = n_per_t * dk_idx + i;
                  state[i] = state[i] * g_[hv_idx];
                  auto product = state[i] * k_[s_idx];
                  auto corrected = product - kv_compensation;
                  auto next_sum = kv_mem + corrected;
                  kv_compensation = (next_sum - kv_mem) - corrected;
                  kv_mem = next_sum;
                }
              }
              kv_mem = simd_sum(kv_mem);

              auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

              float out = 0.0f;
              for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * dk_idx + i;
                state[i] = state[i] + k_[s_idx] * delta;
                out += state[i] * q_[s_idx];
              }
              out = simd_sum(out);
              if (thread_index_in_simdgroup == 0) {
                y[dv_idx] = static_cast<InT>(out);
              }
              q_ += Hk * Dk;
              k_ += Hk * Dk;
              v_ += Hv * Dv;
              y += Hv * Dv;
              g_ += Hv;
              beta_ += Hv;
            }
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              o_state[s_idx] = static_cast<StT>(state[i]);
            }
        """

    return MLXFast.metalKernel(
        name: "gated_delta_step",
        inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
        outputNames: ["y", "state_out"],
        source: source
    )
}

private final class GatedDeltaKernelManager: Sendable {
    static let shared = GatedDeltaKernelManager()
    let kernel: MLXFast.MLXFastKernel?
    private init() { kernel = makeGatedDeltaKernel() }
}

private func gatedDeltaKernel(
    q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray,
    kernel: MLXFast.MLXFastKernel
) -> (MLXArray, MLXArray) {
    let B = k.dim(0)
    let T = k.dim(1)
    let Hk = k.dim(2)
    let Dk = k.dim(3)
    let Hv = v.dim(2)
    let Dv = v.dim(3)

    let outputs = kernel(
        [q, k, v, g, beta, state, MLXArray(T)],
        template: [
            ("InT", q.dtype),
            ("StT", state.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid: (32, Dv, B * Hv),
        threadGroup: (32, 4, 1),
        outputShapes: [[B, T, Hv, Dv], state.shape],
        outputDTypes: [q.dtype, state.dtype]
    )
    return (outputs[0], outputs[1])
}

private func gatedDeltaOps(
    q: MLXArray, k: MLXArray, v: MLXArray, g: MLXArray, beta: MLXArray, state: MLXArray
) -> (MLXArray, MLXArray) {
    var q = q
    var k = k
    let repeatFactor = v.dim(2) / q.dim(2)
    if repeatFactor > 1 {
        q = repeated(q, count: repeatFactor, axis: -2)
        k = repeated(k, count: repeatFactor, axis: -2)
    }

    var state = state
    var ys = [MLXArray]()
    for t in 0 ..< q.dim(1) {
        state = state * expandedDimensions(g[0..., t], axes: [2, 3])
        let kt = expandedDimensions(k[0..., t], axis: -2)
        let kvMem = (state * kt).sum(axis: -1)
        let delta = (v[0..., t] - kvMem) * expandedDimensions(beta[0..., t], axis: -1)
        state = state + kt * expandedDimensions(delta, axis: -1)
        ys.append((state * expandedDimensions(q[0..., t], axis: -2)).sum(axis: -1))
    }
    return (MLX.stacked(ys, axis: 1).asType(q.dtype), state)
}

private func gatedDeltaUpdate(
    q: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, b: MLXArray,
    aLog: MLXArray, dtBias: MLXArray, state: MLXArray?
) -> (MLXArray, MLXArray) {
    let beta = sigmoid(b).asType(.float32)
    let g = computeGatedDeltaG(aLog, a, dtBias)

    var state =
        state ?? MLXArray.zeros([q.dim(0), v.dim(2), v.dim(3), q.dim(3)], dtype: .float32)
    if state.dtype != .float32 {
        state = state.asType(.float32)
    }

    if let kernel = GatedDeltaKernelManager.shared.kernel, q.dim(3) % 32 == 0 {
        return gatedDeltaKernel(q: q, k: k, v: v, g: g, beta: beta, state: state, kernel: kernel)
    }
    return gatedDeltaOps(q: q, k: k, v: v, g: g, beta: beta, state: state)
}

// MARK: - Cache

/// Recurrent state of a Gated DeltaNet layer: the causal-conv tail and the
/// delta-rule state (MambaCache upstream).
public final class Qwen35LinearCache: KVCache, Evaluatable {
    var convState: MLXArray?
    var recurrentState: MLXArray?
    public var offset = 0

    public init() {}

    public func innerState() -> [MLXArray] {
        [convState, recurrentState].compactMap { $0 }
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        fatalError("Qwen35LinearCache holds recurrent state, not keys and values")
    }
}

// MARK: - Language

enum Qwen35Language {

    final class RotaryEmbedding {
        private let invFreq: MLXArray
        private let mropeIndices: MLXArray

        init(dim: Int, base: Float, mropeSection: [Int]) {
            var freq = MLXArray(stride(from: 0, to: dim, by: 2)).asType(.float32)
            freq = freq / Float(dim)
            self.invFreq = 1.0 / pow(MLXArray(base), freq)

            var indices = [Int32](repeating: 0, count: freq.dim(0))
            for (dimension, offset) in [(1, 1), (2, 2)] {
                let end = min(mropeSection[dimension] * 3, indices.count)
                for index in stride(from: offset, to: end, by: 3) {
                    indices[index] = Int32(dimension)
                }
            }
            self.mropeIndices = MLXArray(indices).reshaped(1, 1, 1, -1)
        }

        func callAsFunction(positionIds: MLXArray, dtype: MLX.DType) -> (MLXArray, MLXArray) {
            let pos = positionIds.asType(.float32)
            let inv = invFreq.asType(.float32)[.newAxis, .newAxis, .newAxis, 0...]
            var freqs = pos[0..., 0..., 0..., .newAxis] * inv
            freqs = takeAlong(freqs, mropeIndices, axis: 0).squeezed(axis: 0)

            let emb = concatenated([freqs, freqs], axis: -1)
            return (cos(emb).asType(dtype), sin(emb).asType(dtype))
        }
    }

    static func applyMultimodalRotaryPosEmb(
        q: MLXArray, k: MLXArray, cos: MLXArray, sin: MLXArray
    ) -> (MLXArray, MLXArray) {
        let cos = expandedDimensions(cos, axis: 1)
        let sin = expandedDimensions(sin, axis: 1)
        let rotaryDim = cos.dim(-1)

        func rotate(_ x: MLXArray) -> MLXArray {
            let xRot = x[.ellipsis, ..<rotaryDim]
            let embedded = (xRot * cos) + (Qwen3VLVision.rotateHalf(xRot) * sin)
            if rotaryDim < x.dim(-1) {
                return concatenated([embedded, x[.ellipsis, rotaryDim...]], axis: -1)
            }
            return embedded
        }
        return (rotate(q), rotate(k))
    }

    final class RMSNormGated: Module {
        @ParameterInfo(key: "weight") var weight: MLXArray
        let eps: Float

        init(dimensions: Int, eps: Float = 1e-6) {
            self.eps = eps
            _weight.wrappedValue = MLXArray.ones([dimensions])
            super.init()
        }

        func callAsFunction(_ hiddenStates: MLXArray, gate: MLXArray) -> MLXArray {
            MLXFast.rmsNorm(hiddenStates, weight: weight, eps: eps) * silu(gate)
        }
    }

    final class Attention: Module {
        let numKeyValueHeads: Int
        let numAttentionHeads: Int
        let headDim: Int
        let scale: Float

        @ModuleInfo(key: "q_proj") var qProj: Linear
        @ModuleInfo(key: "k_proj") var kProj: Linear
        @ModuleInfo(key: "v_proj") var vProj: Linear
        @ModuleInfo(key: "o_proj") var oProj: Linear

        @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
        @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

        let rotaryEmbedding: RotaryEmbedding

        init(_ args: Qwen35Configuration.TextConfiguration) {
            self.numKeyValueHeads = args.kvHeads
            self.numAttentionHeads = args.attentionHeads
            self.headDim = args.headDim
            self.scale = pow(Float(headDim), -0.5)

            _qProj.wrappedValue = Linear(
                args.hiddenSize, numAttentionHeads * headDim * 2, bias: args.attentionBias)
            _kProj.wrappedValue = Linear(
                args.hiddenSize, numKeyValueHeads * headDim, bias: args.attentionBias)
            _vProj.wrappedValue = Linear(
                args.hiddenSize, numKeyValueHeads * headDim, bias: args.attentionBias)
            _oProj.wrappedValue = Linear(
                numAttentionHeads * headDim, args.hiddenSize, bias: args.attentionBias)

            _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
            _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)

            self.rotaryEmbedding = RotaryEmbedding(
                dim: Int(Float(headDim) * args.partialRotaryFactor), base: args.ropeTheta,
                mropeSection: args.mropeSection)
            super.init()
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXArray?, cache: KVCache?, positionIds: MLXArray
        ) -> MLXArray {
            let B = x.dim(0)
            let L = x.dim(1)

            let qSplit = qProj(x).reshaped(B, L, numAttentionHeads, -1).split(parts: 2, axis: -1)
            var queries = qNorm(qSplit[0]).transposed(0, 2, 1, 3)
            let gate = qSplit[1].reshaped(B, L, -1)

            var keys = kNorm(kProj(x).reshaped(B, L, numKeyValueHeads, -1)).transposed(0, 2, 1, 3)
            var values = vProj(x).reshaped(B, L, numKeyValueHeads, -1).transposed(0, 2, 1, 3)

            let (cosValues, sinValues) = rotaryEmbedding(positionIds: positionIds, dtype: x.dtype)
            (queries, keys) = applyMultimodalRotaryPosEmb(
                q: queries, k: keys, cos: cosValues, sin: sinValues)

            if let cache {
                (keys, values) = cache.update(keys: keys, values: values)
            }

            let output = MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: mask
            )
            .transposed(0, 2, 1, 3)
            .reshaped(B, L, -1)

            return oProj(output * sigmoid(gate))
        }
    }

    final class MLP: Module, UnaryLayer {
        @ModuleInfo(key: "gate_proj") var gateProj: Linear
        @ModuleInfo(key: "down_proj") var downProj: Linear
        @ModuleInfo(key: "up_proj") var upProj: Linear

        init(dimensions: Int, hiddenDimensions: Int) {
            _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
            _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: false)
            _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: false)
            super.init()
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            downProj(silu(gateProj(x)) * upProj(x))
        }
    }

    final class SparseMoeBlock: Module, UnaryLayer {
        let topK: Int
        let normTopkProb: Bool

        @ModuleInfo(key: "gate") var gate: Linear
        @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
        @ModuleInfo(key: "shared_expert") var sharedExpert: MLP
        @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

        init(_ args: Qwen35Configuration.TextConfiguration) {
            self.topK = args.numExpertsPerTok
            self.normTopkProb = args.normTopkProb

            _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
            _switchMLP.wrappedValue = SwitchGLU(
                inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize,
                numExperts: args.numExperts)
            _sharedExpert.wrappedValue = MLP(
                dimensions: args.hiddenSize, hiddenDimensions: args.sharedExpertIntermediateSize)
            _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
            super.init()
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let gates = softmax(gate(x), axis: -1, precise: true)

            let kth = gates.dim(-1) - topK
            let inds = argPartition(gates, kth: kth, axis: -1)[.ellipsis, kth...]
            var scores = takeAlong(gates, inds, axis: -1)
            if normTopkProb {
                scores = scores / scores.sum(axis: -1, keepDims: true)
            }

            let y = switchMLP(x, inds)
            let combined = (y * expandedDimensions(scores, axis: -1)).sum(axis: -2)

            return combined + sigmoid(sharedExpertGate(x)) * sharedExpert(x)
        }
    }

    final class GatedDeltaNet: Module {
        let numVHeads: Int
        let numKHeads: Int
        let headKDim: Int
        let headVDim: Int
        let keyDim: Int
        let valueDim: Int
        let convKernelSize: Int
        let convDim: Int

        @ModuleInfo(key: "conv1d") var conv1d: Conv1d
        @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
        @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
        @ModuleInfo(key: "in_proj_b") var inProjB: Linear
        @ModuleInfo(key: "in_proj_a") var inProjA: Linear

        @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
        @ParameterInfo(key: "A_log") var aLog: MLXArray

        @ModuleInfo(key: "norm") var norm: RMSNormGated
        @ModuleInfo(key: "out_proj") var outProj: Linear

        init(_ args: Qwen35Configuration.TextConfiguration) {
            self.numVHeads = args.linearNumValueHeads
            self.numKHeads = args.linearNumKeyHeads
            self.headKDim = args.linearKeyHeadDim
            self.headVDim = args.linearValueHeadDim
            self.keyDim = headKDim * numKHeads
            self.valueDim = headVDim * numVHeads
            self.convKernelSize = args.linearConvKernelDim
            self.convDim = keyDim * 2 + valueDim

            _conv1d.wrappedValue = Conv1d(
                inputChannels: convDim, outputChannels: convDim, kernelSize: convKernelSize,
                groups: convDim, bias: false)

            _inProjQKV.wrappedValue = Linear(args.hiddenSize, convDim, bias: false)
            _inProjZ.wrappedValue = Linear(args.hiddenSize, valueDim, bias: false)
            _inProjB.wrappedValue = Linear(args.hiddenSize, numVHeads, bias: false)
            _inProjA.wrappedValue = Linear(args.hiddenSize, numVHeads, bias: false)

            _dtBias.wrappedValue = MLXArray.ones([numVHeads])
            _aLog.wrappedValue = MLXArray.zeros([numVHeads])

            _norm.wrappedValue = RMSNormGated(dimensions: headVDim, eps: args.rmsNormEps)
            _outProj.wrappedValue = Linear(valueDim, args.hiddenSize, bias: false)
            super.init()
        }

        func callAsFunction(_ inputs: MLXArray, cache: Qwen35LinearCache?) -> MLXArray {
            let B = inputs.dim(0)
            let S = inputs.dim(1)

            let mixedQKV = inProjQKV(inputs)
            let z = inProjZ(inputs).reshaped(B, S, numVHeads, headVDim)
            let b = inProjB(inputs)
            let a = inProjA(inputs)

            let convState =
                cache?.convState
                ?? MLXArray.zeros([B, max(0, convKernelSize - 1), convDim], dtype: inputs.dtype)
            let convInput = concatenated([convState, mixedQKV], axis: 1)
            if let cache, convKernelSize > 1 {
                cache.convState = contiguous(convInput[0..., (-(convKernelSize - 1))..., 0...])
            }

            let convOut = silu(conv1d(convInput))
            let split = convOut.split(indices: [keyDim, 2 * keyDim], axis: -1)
            let q = split[0].reshaped(B, S, numKHeads, headKDim)
            let k = split[1].reshaped(B, S, numKHeads, headKDim)
            let v = split[2].reshaped(B, S, numVHeads, headVDim)

            let dtype = q.dtype
            let invScale = pow(Float(headKDim), -0.5)
            let qNormed =
                MLXArray(pow(invScale, 2)).asType(dtype)
                * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: 1e-6)
            let kNormed =
                MLXArray(invScale).asType(dtype)
                * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: 1e-6)

            let (out, state) = gatedDeltaUpdate(
                q: qNormed, k: kNormed, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
                state: cache?.recurrentState)

            if let cache {
                cache.recurrentState = state
                cache.offset += S
            }

            return outProj(norm(out, gate: z).reshaped(B, S, -1))
        }
    }

    final class DecoderLayer: Module {
        let isLinear: Bool

        @ModuleInfo(key: "self_attn") var selfAttn: Attention?
        @ModuleInfo(key: "linear_attn") var linearAttn: GatedDeltaNet?

        @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
        @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

        @ModuleInfo(key: "mlp") var mlp: Module

        init(_ args: Qwen35Configuration.TextConfiguration, layerIdx: Int) {
            self.isLinear = (layerIdx + 1) % args.fullAttentionInterval != 0

            if isLinear {
                _linearAttn.wrappedValue = GatedDeltaNet(args)
            } else {
                _selfAttn.wrappedValue = Attention(args)
            }
            if args.numExperts > 0 {
                _mlp.wrappedValue = SparseMoeBlock(args)
            } else {
                _mlp.wrappedValue = MLP(
                    dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
            }

            _inputLayerNorm.wrappedValue = RMSNorm(
                dimensions: args.hiddenSize, eps: args.rmsNormEps)
            _postAttentionLayerNorm.wrappedValue = RMSNorm(
                dimensions: args.hiddenSize, eps: args.rmsNormEps)
            super.init()
        }

        func callAsFunction(
            _ x: MLXArray, attentionMask: MLXArray?, cache: KVCache?, positionIds: MLXArray
        ) -> MLXArray {
            let r: MLXArray
            if isLinear {
                r = linearAttn!(inputLayerNorm(x), cache: cache as? Qwen35LinearCache)
            } else {
                r = selfAttn!(
                    inputLayerNorm(x), mask: attentionMask, cache: cache, positionIds: positionIds)
            }
            let h = x + r
            return h + (mlp as! UnaryLayer)(postAttentionLayerNorm(h))
        }
    }

    final class Model: Module {
        @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
        @ModuleInfo(key: "layers") var layers: [DecoderLayer]
        @ModuleInfo(key: "norm") var norm: RMSNorm

        let faIdx: Int

        init(_ args: Qwen35Configuration.TextConfiguration) {
            _embedTokens.wrappedValue = Embedding(
                embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
            _layers.wrappedValue = (0 ..< args.hiddenLayers).map {
                DecoderLayer(args, layerIdx: $0)
            }
            _norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
            self.faIdx = args.fullAttentionInterval - 1
            super.init()
        }

        func callAsFunction(_ hidden: MLXArray, cache: [KVCache]?, positionIds: MLXArray)
            -> MLXArray
        {
            var hidden = hidden
            let faMask = createAttentionMask(h: hidden, cache: cache.map { [$0[faIdx]] })
            for (index, layer) in layers.enumerated() {
                hidden = layer(
                    hidden, attentionMask: faMask, cache: cache?[index], positionIds: positionIds)
            }
            return norm(hidden)
        }
    }

    final class LanguageModel: Module {
        @ModuleInfo var model: Model
        @ModuleInfo(key: "lm_head") var lmHead: Linear?

        init(_ args: Qwen35Configuration.TextConfiguration) {
            self.model = Model(args)
            if !args.tieWordEmbeddings {
                _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
            }
            super.init()
        }

        func callAsFunction(_ hidden: MLXArray, cache: [KVCache]?, positionIds: MLXArray)
            -> MLXArray
        {
            let out = model(hidden, cache: cache, positionIds: positionIds)
            if let lmHead {
                return lmHead(out)
            }
            return model.embedTokens.asLinear(out)
        }
    }
}

// MARK: - Model

public final class Qwen35: Module, VisionLanguageModel {
    @ModuleInfo(key: "vision_tower") private var visionModel: Qwen3VLVision.VisionModel
    @ModuleInfo(key: "language_model") private var languageModel: Qwen35Language.LanguageModel

    public let config: Qwen35Configuration
    public var processorConfig = Qwen3VLProcessorConfiguration()

    /// M-RoPE position of the next token minus its cache offset, set by prefill.
    private var ropeDelta = 0

    public init(_ config: Qwen35Configuration) {
        self.config = config
        _visionModel.wrappedValue = Qwen3VLVision.VisionModel(config.visionConfiguration)
        _languageModel.wrappedValue = Qwen35Language.LanguageModel(config.textConfiguration)
    }

    public func newCache() -> [KVCache] {
        languageModel.model.layers.map { layer in
            layer.isLinear ? Qwen35LinearCache() as KVCache : KVCacheSimple()
        }
    }

    private func cacheOffset(_ cache: [KVCache]?) -> Int {
        cache?[languageModel.model.faIdx].offset ?? 0
    }

    public func encodeImage(rgb: UnsafePointer<UInt8>, width: Int, height: Int)
        -> ImageEmbedding
    {
        qwen3VLEncodeImage(
            visionModel, config: config.visionConfiguration, processor: processorConfig,
            rgb: rgb, width: width, height: height)
    }

    public func prefill(
        _ inputs: MLXArray, images: [(ImageEmbedding, Int)], cache: [KVCache]
    ) -> MLXArray {
        var hidden = languageModel.model.embedTokens(inputs)
        let (positions, _, delta) = qwen3VLSplice(&hidden, length: inputs.dim(1), images: images)
        ropeDelta = delta
        return languageModel(hidden, cache: cache, positionIds: positions)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let offset = cacheOffset(cache) + ropeDelta
        return languageModel(
            languageModel.model.embedTokens(inputs), cache: cache,
            positionIds: qwen3VLTextPositions(length: inputs.dim(1), offset: offset))
    }

    public func resetPositions() {
        ropeDelta = 0
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let shiftNormWeights = weights.contains { key, value in
            key.contains("conv1d.weight") && value.dim(-1) != 1
        }
        let normKeys = [
            ".input_layernorm.weight", ".post_attention_layernorm.weight", "model.norm.weight",
            ".q_norm.weight", ".k_norm.weight",
        ]

        var sanitized: [String: MLXArray] = [:]
        for (originalKey, originalValue) in weights where !originalKey.contains("mtp.") {
            var key = originalKey
            var value = originalValue

            if key.contains("model.language_model") {
                key = key.replacingOccurrences(of: "model.language_model", with: "language_model.model")
            } else if key.contains("model.visual") {
                key = key.replacingOccurrences(of: "model.visual", with: "vision_tower")
            } else if key.hasPrefix("model.") {
                key = "language_model." + key
            } else if key.hasPrefix("lm_head") {
                key = "language_model." + key
            }

            if config.textConfiguration.tieWordEmbeddings && key.contains("lm_head") {
                continue
            }
            if key.contains("conv1d.weight") && value.dim(-1) != 1 {
                value = value.movedAxis(source: 2, destination: 1)
            }
            if shiftNormWeights && value.ndim == 1
                && normKeys.contains(where: { key.hasSuffix($0) })
            {
                value = value + MLXArray(1, dtype: value.dtype)
            }
            sanitized[key] = value
        }

        return visionModel.sanitize(weights: sanitized)
    }
}
