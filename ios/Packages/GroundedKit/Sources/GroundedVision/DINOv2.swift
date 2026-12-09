import CoreGraphics
import CoreML
import Foundation

/// DINOv2-small on the Neural Engine: the same CLS feature the Mac learner measures
/// (`perception._encode`), from `scripts/convert_dinov2_coreml.py`. Preprocessing follows the
/// Hugging Face processor: shortest side to 256 (bicubic), centre crop 224. Normalization is inside
/// the model.
public final class DINOv2Encoder: @unchecked Sendable {
    public let name: String
    private let model: MLModel
    private let lock = NSLock()

    /// `url` is a compiled model (`.mlmodelc`, as bundled in the app) or an `.mlpackage`, which is
    /// compiled on first use.
    public init(url: URL, computeUnits: MLComputeUnits = .all) throws {
        let compiled = url.pathExtension == "mlmodelc" ? url : try MLModel.compileModel(at: url)
        let configuration = MLModelConfiguration()
        #if targetEnvironment(simulator)
        // The Simulator's GPU path returns zeros for this model; its CPU path is exact.
        configuration.computeUnits = .cpuOnly
        #else
        configuration.computeUnits = computeUnits
        #endif
        model = try MLModel(contentsOf: compiled, configuration: configuration)
        let metadata = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        name = metadata?["encoder"] ?? "dinov2-small:local"
    }

    /// The bundled model of an app, if present.
    public static func bundled(in bundle: Bundle = .main) -> DINOv2Encoder? {
        guard let url = bundle.url(forResource: "DINOv2Small", withExtension: "mlmodelc") else { return nil }
        return try? DINOv2Encoder(url: url)
    }

    public func features(of image: CGImage) throws -> [Double] {
        guard let input = Self.preprocess(image) else { throw PerceptionError.emptyCrop }
        let value = try MLFeatureValue(cgImage: input, pixelsWide: 224, pixelsHigh: 224,
                                       pixelFormatType: kCVPixelFormatType_32BGRA, options: nil)
        let provider = try MLDictionaryFeatureProvider(dictionary: ["image": value])
        lock.lock()
        defer { lock.unlock() }
        guard let output = try model.prediction(from: provider).featureValue(for: "features")?.multiArrayValue
        else { throw PerceptionError.noFeatures }
        return try Perception.checked((0..<output.count).map { output[$0].doubleValue })
    }

    /// Resize the shortest side to 256 and take the centre 224 × 224, as the processor does.
    static func preprocess(_ image: CGImage) -> CGImage? {
        let w = CGFloat(image.width), h = CGFloat(image.height)
        guard w > 0, h > 0 else { return nil }
        let scale = 256 / min(w, h)
        let drawn = CGSize(width: (w * scale).rounded(), height: (h * scale).rounded())
        guard let context = CGContext(data: nil, width: 224, height: 224, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { return nil }
        context.interpolationQuality = .high
        let origin = CGPoint(x: ((224 - drawn.width) / 2).rounded(.down), y: ((224 - drawn.height) / 2).rounded(.down))
        context.draw(image, in: CGRect(origin: origin, size: drawn))
        return context.makeImage()
    }
}
