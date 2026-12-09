import CoreGraphics
import CoreImage
import Foundation
import GroundedLearner
import ImageIO
import Vision

/// On-device perception with Apple Vision. Everything here is measurement: outlines and feature
/// vectors, never names. Runs on the iPhone's Neural Engine; no model is downloaded or sent anywhere.
public enum Perception {
    /// The encoder in use. DINOv2-small (the Mac learner's encoder, converted to Core ML) when its
    /// model is available, otherwise Apple's built-in Vision feature print.
    public static var dinov2: DINOv2Encoder?

    /// The encoder name stored with every example, so views from different encoders never mix.
    public static var encoder: String { dinov2?.name ?? visionEncoder }
    public static var visionEncoder: String { "vision-featureprint-r\(VNGenerateImageFeaturePrintRequest.currentRevision)" }

    /// Starting similarity distributions for Vision feature prints, measured on the object-discovery
    /// development split (docs/OBJECT_DISCOVERY_DATA.json; 62 masked targets, 28 labels): a reframed
    /// crop of the same target 0.93 ± 0.05, the same label in different photos 0.58 ± 0.09, different
    /// labels 0.41 ± 0.13. Feature prints are not centred like DINOv2 (0.88 / 0.20 / 0.03), so the
    /// DINOv2 prior would make every view look alike. The learner re-estimates these from its own
    /// taught examples as it is taught. See docs/ON_DEVICE.md.
    public static func registerCalibration() {
        Calibration.defaults["vision-featureprint"] = visionDefault
    }

    public static var visionDefault = Calibration(instance: Spread(0.93, 0.05), category: Spread(0.58, 0.09),
                                                  different: Spread(0.41, 0.13))

    /// A candidate object in a photo. `bbox` is normalized with a top-left origin.
    public struct Outline: Identifiable, Sendable {
        public var id: Int
        public var bbox: CGRect
        /// The crop with everything outside the outline cleared, when an outline exists.
        public var cutout: CGImage?
        public var area: Double { Double(bbox.width * bbox.height) }
    }

    /// Features of an image (a crop of a thing, or a whole scene) with the encoder in use.
    public static func features(of image: CGImage) throws -> [Double] {
        if let dinov2 { return try dinov2.features(of: image) }
        return try visionFeatures(of: image)
    }

    /// Apple's built-in feature print.
    public static func visionFeatures(of image: CGImage) throws -> [Double] {
        let request = VNGenerateImageFeaturePrintRequest()
        request.imageCropAndScaleOption = .scaleFit
        try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
        guard let print = request.results?.first else { throw PerceptionError.noFeatures }
        return try checked(print.doubles)
    }

    /// A feature vector that can be evidence: finite and not all zeros. A degenerate vector means the
    /// encoder failed; storing it would make every later view look the same.
    public static func checked(_ v: [Double]) throws -> [Double] {
        guard !v.isEmpty, v.allSatisfy(\.isFinite), v.contains(where: { abs($0) > 1e-9 }) else { throw PerceptionError.degenerate }
        return v
    }

    /// Foreground objects Vision can separate in a photo, largest first. Empty when none are found
    /// (or the Neural Engine is unavailable, as in the Simulator); choose a box by pointing instead.
    public static func outlines(in image: CGImage, limit: Int = 6) -> [Outline] {
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        guard (try? handler.perform([request])) != nil, let result = request.results?.first else {
            return salientBoxes(in: image, limit: limit)
        }
        var found: [Outline] = []
        for index in result.allInstances.sorted() {
            guard let mask = try? result.generateScaledMaskForImage(forInstances: [index], from: handler),
                let box = boundingBox(of: mask)
            else { continue }
            found.append(Outline(id: index, bbox: box, cutout: cutout(image, mask: mask, box: box)))
        }
        return Array(found.sorted { $0.area > $1.area }.prefix(limit))
    }

    /// Boxes around salient objects, when instance outlines are unavailable. No cutout.
    static func salientBoxes(in image: CGImage, limit: Int) -> [Outline] {
        let request = VNGenerateObjectnessBasedSaliencyImageRequest()
        guard (try? VNImageRequestHandler(cgImage: image, options: [:]).perform([request])) != nil,
            let objects = request.results?.first?.salientObjects
        else { return [] }
        return objects.prefix(limit).enumerated().compactMap { i, o in
            // Vision boxes have a bottom-left origin.
            let b = o.boundingBox
            let box = CGRect(x: b.minX, y: 1 - b.maxY, width: b.width, height: b.height)
            return box.width * box.height < 0.01 ? nil : Outline(id: 1000 + i, bbox: box, cutout: nil)
        }
    }

    /// The outline under a point (normalized, top-left origin), if any.
    public static func outline(at point: CGPoint, in outlines: [Outline]) -> Outline? {
        outlines.filter { $0.bbox.insetBy(dx: -0.02, dy: -0.02).contains(point) }.min { $0.area < $1.area }
    }

    /// A box around a pointed-at spot when no outline was found there.
    public static func box(around point: CGPoint, size: Double = 0.4) -> CGRect {
        let s = CGFloat(size)
        let x = min(max(point.x - s / 2, 0), 1 - s), y = min(max(point.y - s / 2, 0), 1 - s)
        return CGRect(x: x, y: y, width: s, height: s)
    }

    /// Crop a normalized (top-left origin) box with a margin of context, as the Mac crops regions.
    public static func crop(_ image: CGImage, to box: CGRect, margin: CGFloat = 0.08) -> CGImage? {
        let w = CGFloat(image.width), h = CGFloat(image.height)
        let padded = box.insetBy(dx: -box.width * margin, dy: -box.height * margin)
            .intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        let rect = CGRect(x: padded.minX * w, y: padded.minY * h, width: padded.width * w, height: padded.height * h).integral
        return image.cropping(to: rect)
    }

    /// Everything perception measures for one chosen region of a photo.
    public static func view(of image: CGImage, box: CGRect, cutout: CGImage? = nil, session: String,
                            placeID: String?, asset: String?, scene: [Double]?) throws -> Sight {
        guard let region = crop(image, to: box) else { throw PerceptionError.emptyCrop }
        let features = try Perception.features(of: region)
        return Sight(session: session, features: features, encoder: encoder,
                    bbox: [box.minX, box.minY, box.width, box.height].map(Double.init), scene: scene,
                    sceneEncoder: scene == nil ? nil : encoder, placeID: placeID, asset: asset)
    }

    static func boundingBox(of mask: CVPixelBuffer) -> CGRect? {
        CVPixelBufferLockBaseAddress(mask, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
        let w = CVPixelBufferGetWidth(mask), h = CVPixelBufferGetHeight(mask)
        let stride = CVPixelBufferGetBytesPerRow(mask)
        guard let base = CVPixelBufferGetBaseAddress(mask) else { return nil }
        let format = CVPixelBufferGetPixelFormatType(mask)
        var minX = w, minY = h, maxX = -1, maxY = -1
        for y in Swift.stride(from: 0, to: h, by: 2) {
            let row = base.advanced(by: y * stride)
            for x in Swift.stride(from: 0, to: w, by: 2) {
                let on: Bool
                if format == kCVPixelFormatType_OneComponent32Float {
                    on = row.assumingMemoryBound(to: Float.self)[x] > 0.5
                } else {
                    on = row.assumingMemoryBound(to: UInt8.self)[x] > 127
                }
                if on {
                    minX = min(minX, x); maxX = max(maxX, x)
                    minY = min(minY, y); maxY = max(maxY, y)
                }
            }
        }
        guard maxX >= minX, maxY >= minY else { return nil }
        let box = CGRect(x: CGFloat(minX) / CGFloat(w), y: CGFloat(minY) / CGFloat(h),
                         width: CGFloat(maxX - minX + 2) / CGFloat(w), height: CGFloat(maxY - minY + 2) / CGFloat(h))
        return box.width * box.height < 0.0015 ? nil : box
    }

    static func cutout(_ image: CGImage, mask: CVPixelBuffer, box: CGRect) -> CGImage? {
        let source = CIImage(cgImage: image)
        var maskImage = CIImage(cvPixelBuffer: mask)
        maskImage = maskImage.transformed(by: CGAffineTransform(scaleX: source.extent.width / maskImage.extent.width,
                                                                y: source.extent.height / maskImage.extent.height))
        let clear = CIImage(color: .clear).cropped(to: source.extent)
        let blended = source.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: clear, kCIInputMaskImageKey: maskImage])
        let w = source.extent.width, h = source.extent.height
        let rect = CGRect(x: box.minX * w, y: (1 - box.maxY) * h, width: box.width * w, height: box.height * h).integral
        return CIContext().createCGImage(blended.cropped(to: rect), from: rect)
    }
}

public enum PerceptionError: Error, LocalizedError {
    case noFeatures, emptyCrop, degenerate
    public var errorDescription: String? {
        switch self {
        case .noFeatures: "Vision returned no features for this image."
        case .emptyCrop: "The selected area is empty."
        case .degenerate: "The image encoder returned no usable features, so nothing was recorded."
        }
    }
}

extension VNFeaturePrintObservation {
    var doubles: [Double] {
        data.withUnsafeBytes { raw -> [Double] in
            switch elementType {
            case .float: return raw.bindMemory(to: Float.self).prefix(elementCount).map(Double.init)
            case .double: return Array(raw.bindMemory(to: Double.self).prefix(elementCount))
            default: return []
            }
        }
    }
}
