import Foundation
import MLX

public struct THW: Sendable {
    public let t: Int
    public let h: Int
    public let w: Int

    public init(_ t: Int, _ h: Int, _ w: Int) {
        self.t = t
        self.h = h
        self.w = w
    }

    public var product: Int { t * h * w }
}

/// One image's vision-tower output: the embeddings for its placeholder span,
/// the per-layer deepstack features, and the merged t/h/w grid.
public final class ImageEmbedding {
    public let embeddings: MLXArray
    public let deepstack: [MLXArray]
    public let grid: THW

    init(embeddings: MLXArray, deepstack: [MLXArray], grid: THW) {
        self.embeddings = embeddings
        self.deepstack = deepstack
        self.grid = grid
    }

    public var tokenCount: Int { embeddings.dim(0) }
}

/// A language model that runs its vision tower on harness-decoded RGB8 images
/// and prefills with the embeddings spliced into the harness placeholder spans.
public protocol VisionLanguageModel: LanguageModel {
    func encodeImage(rgb: UnsafePointer<UInt8>, width: Int, height: Int) throws
        -> ImageEmbedding
    func prefill(_ inputs: MLXArray, images: [(ImageEmbedding, Int)], cache: [KVCache])
        -> MLXArray
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray]
    /// Clears position state left by a previous multimodal prefill.
    func resetPositions()
}

extension VisionLanguageModel {
    public func prepare(_ input: MLXArray, cache: [KVCache], windowSize: Int?) throws -> MLXArray {
        resetPositions()
        let prefillStepSize = windowSize ?? 512
        var y = input
        while y.shape[1] > prefillStepSize {
            _ = self(y[0 ..< 1, 0 ..< prefillStepSize], cache: cache.isEmpty ? nil : cache)
            eval(cache)
            y = y[0 ..< 1, prefillStepSize ..< y.shape[1]]
        }
        return y
    }
}
