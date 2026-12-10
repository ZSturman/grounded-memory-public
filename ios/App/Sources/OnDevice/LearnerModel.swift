import CoreGraphics
import Foundation
import GroundedLearner
import GroundedVision
import SwiftUI
import UIKit

/// The on-device learner as the app sees it: memory from the append-only log on this phone,
/// perception on the Neural Engine, and the test → teach → validate loop running in the background.
@MainActor
final class LearnerModel: ObservableObject {
    @Published private(set) var version = 0
    @Published var place: Place? { didSet { session = UUID().uuidString } }
    @Published private(set) var validating = false
    @Published var error: String?
    @Published private(set) var lastDeployment: String?

    let learner: Learner
    let store: LearnerStore?
    private(set) var session = UUID().uuidString
    private var sinceValidation = 0
    /// Validate after this many teachings.
    static let validationInterval = 5

    /// Measured on this device: what the person can check against docs/ON_DEVICE.md.
    struct Diagnostics {
        var modelLoad: Double?
        var memoryLoad: Double = 0
        var events = 0
        var perception: [Double] = []
        var recognition: [Double] = []
        var footprintMB: Double { LearnerModel.footprintMB() }
    }
    @Published private(set) var diagnostics = Diagnostics()

    init() {
        Perception.registerCalibration()
        let started = Date()
        Perception.dinov2 = DINOv2Encoder.bundled()
        var measured = Diagnostics()
        if Perception.dinov2 != nil { measured.modelLoad = Date().timeIntervalSince(started) }
        let store = try? Self.makeStore()
        let loadStarted = Date()
        self.store = store
        let loaded = store?.load() ?? (events: [], skipped: 0)
        learner = Learner(events: loaded.events)
        _ = learner.snapshot
        measured.memoryLoad = Date().timeIntervalSince(loadStarted)
        measured.events = loaded.events.count
        diagnostics = measured
        if loaded.skipped > 0 { error = "Skipped \(loaded.skipped) unreadable line\(loaded.skipped == 1 ? "" : "s") at the end of memory." }
        learner.onAppend = { [weak self] event in
            do { try store?.append(event) } catch { Task { @MainActor in self?.error = "Couldn't save: \(error.localizedDescription)" } }
        }
        if let id = UserDefaults.standard.string(forKey: "place") { place = learner.memory.places[id] }
    }

    /// The standard store; UI tests (Debug builds only) use a separate one, emptied when they ask.
    private static func makeStore() throws -> LearnerStore {
        #if DEBUG
        let env = ProcessInfo.processInfo.environment
        if env["GM_UITEST_STORE"] != nil {
            let base = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
                .appendingPathComponent("Grounded Memory UI tests", isDirectory: true)
            if env["GM_UITEST_FRESH"] == "1" { try? FileManager.default.removeItem(at: base) }
            return try LearnerStore(root: base)
        }
        #endif
        return try LearnerStore.standard()
    }

    nonisolated static func footprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : 0
    }

    private func record(perception: Double, recognition: Double) {
        diagnostics.perception = Array((diagnostics.perception + [perception]).suffix(50))
        diagnostics.recognition = Array((diagnostics.recognition + [recognition]).suffix(50))
    }

    var encoderDescription: String {
        #if targetEnvironment(simulator)
        let units = "on the CPU (Simulator)"
        #else
        let units = "on the Neural Engine"  // Core ML's compute plan: 312 of 314 operations (DeviceSelfTest)
        #endif
        return Perception.dinov2 != nil ? "DINOv2-small \(units) (same features as the Mac learner)"
            : "Apple Vision feature print (DINOv2 model not bundled)"
    }

    // MARK: places

    func choosePlace(_ place: Place?) {
        self.place = place
        UserDefaults.standard.set(place?.id, forKey: "place")
    }

    func addPlace(name: String, kind: String) {
        let p = learner.place(named: name, kind: kind.isEmpty ? nil : kind)
        choosePlace(p)
        version += 1
    }

    // MARK: perception

    struct Photo: Identifiable {
        let id = UUID()
        let image: CGImage
        let outlines: [Perception.Outline]
        let scene: [Double]?
    }

    /// Outlines and surroundings of a photo, measured off the main thread.
    nonisolated func analyze(_ image: CGImage) async -> Photo {
        let outlines = Perception.outlines(in: image)
        let scene = try? Perception.features(of: image)
        return Photo(image: image, outlines: outlines, scene: scene)
    }

    /// The view of one region, and what the learner makes of it before anything is taught.
    func assess(_ photo: Photo, box: CGRect) async throws -> (Sight, Recognition) {
        let place = self.place?.id
        let session = self.session
        let crop = Perception.crop(photo.image, to: box)
        let asset = crop.flatMap { UIImage(cgImage: $0).jpegData(compressionQuality: 0.7) }.flatMap { try? store?.saveAsset($0) }
        let started = Date()
        let view = try await Task.detached(priority: .userInitiated) {
            try Perception.view(of: photo.image, box: box, session: session, placeID: place, asset: asset, scene: photo.scene)
        }.value
        let perceived = Date()
        let recognition = learner.recognize(view)
        record(perception: perceived.timeIntervalSince(started), recognition: Date().timeIntervalSince(perceived))
        return (view, recognition)
    }

    /// Recognize without saving anything (live mode).
    func glance(_ image: CGImage, box: CGRect) async -> Recognition? {
        let place = self.place?.id
        guard let view = try? await Task.detached(priority: .utility, operation: {
            try Perception.view(of: image, box: box, session: "live", placeID: place, asset: nil, scene: nil)
        }).value else { return nil }
        return learner.recognize(view)
    }

    // MARK: teaching

    @discardableResult
    func teach(_ view: Sight, reply: Reply, recognition: Recognition, question: Question?) -> Teaching? {
        let taught = learner.teach(view, reply: reply, recognition: recognition, question: question)
        version += 1
        if taught?.skipped == false && taught?.reinforced == false {
            sinceValidation += 1
            if sinceValidation >= Self.validationInterval { validate() }
        }
        return taught
    }

    /// What a reply did, in words for the person who gave it.
    func describe(_ t: Teaching?, label: String) -> String {
        guard let t else { return "Nothing was learned from that one." }
        if t.skipped { return "Nothing was learned from that one." }
        if t.reinforced {
            return "Confirmed: \(label). It looks just like one you already taught me, so it counts as a passed test, not a new example."
        }
        if t.sighting.basis == "rejected" { return "Noted: not \(t.sighting.negativeFor.map(learner.memory.label).joined(separator: " or ")). Nothing earlier was changed." }
        let wrong = t.sighting.negativeFor.map(learner.memory.label)
        if !wrong.isEmpty { return "Corrected: \(label), not \(wrong.joined(separator: " or ")). My guess is kept as a counterexample; nothing earlier was changed." }
        if t.sighting.before?.decision == .known { return "Confirmed: \(label), remembered as a new example (it looks different from the ones I had)." }
        return "Learned: \(label)."
    }

    func withdraw(_ sighting: String) {
        learner.withdraw(sighting: sighting)
        version += 1
    }

    // MARK: the loop

    /// Held-out validation in the background; deploys a different policy only through the gate.
    func validate() {
        guard !validating else { return }
        sinceValidation = 0
        validating = true
        let memory = learner.memory
        let policy = learner.policy
        Task {
            let run = await Task.detached(priority: .utility) { Loop.validate(memory, deployed: policy) }.value
            validating = false
            guard let run else {
                lastDeployment = "Validation needs at least \(Loop.minimumViews) taught views of \(Loop.minimumCategories) kinds."
                return
            }
            learner.record(run)
            if run.chosen != learner.policy.name, let next = Loop.candidates.first(where: { $0.name == run.chosen }) {
                learner.deploy(next, run: run.id, reason: run.reason)
                lastDeployment = "Deployed \(next.name). \(run.reason)"
            } else {
                lastDeployment = run.reason
            }
            version += 1
        }
    }

    var trials: [Trial] { Loop.trials(learner.memory) }

    func asset(_ name: String?) -> UIImage? {
        guard let name, let url = store?.assetURL(name) else { return nil }
        return UIImage(contentsOfFile: url.path)
    }

    func reset() {
        do {
            _ = try store?.archiveAndReset()
            error = "Memory archived on this phone. Restart the app to begin again."
        } catch { self.error = error.localizedDescription }
    }
}

enum ImageTools {
    /// An upright CGImage no larger than `maxSide`, whatever the photo's EXIF orientation.
    static func upright(_ image: UIImage, maxSide: CGFloat = 1600) -> CGImage? {
        let scale = min(1, maxSide / max(image.size.width, image.size.height))
        let size = CGSize(width: (image.size.width * scale).rounded(), height: (image.size.height * scale).rounded())
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        return UIGraphicsImageRenderer(size: size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }.cgImage
    }
}
