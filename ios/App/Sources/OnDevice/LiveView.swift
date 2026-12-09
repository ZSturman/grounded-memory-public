import AVFoundation
import CoreImage
import GroundedLearner
import SwiftUI

/// Point the camera at things: the learner names what is in the frame's centre as it goes, without
/// remembering anything until you choose Teach this.
struct LiveView: View {
    @EnvironmentObject var model: LearnerModel
    @StateObject private var camera = LiveCamera()
    @State private var recognition: Recognition?
    @State private var running = false
    let teach: (CGImage) -> Void

    static let focus = CGRect(x: 0.2, y: 0.25, width: 0.6, height: 0.5)

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if camera.available {
                LivePreview(session: camera.session).ignoresSafeArea()
                GeometryReader { g in
                    RoundedRectangle(cornerRadius: 18)
                        .stroke(.white.opacity(0.9), style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
                        .frame(width: g.size.width * Self.focus.width, height: g.size.height * Self.focus.height)
                        .position(x: g.size.width * Self.focus.midX, y: g.size.height * Self.focus.midY)
                }
                .ignoresSafeArea()
                .allowsHitTesting(false)
            } else {
                ContentUnavailableView("No camera", systemImage: "camera.fill",
                                       description: Text("Live recognition needs the iPhone camera. Use Teach with a photo instead."))
                    .foregroundStyle(.white)
            }
            VStack {
                PlaceBar().padding(10).background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12)).padding()
                Spacer()
                VStack(alignment: .leading, spacing: 8) {
                    if let r = recognition {
                        HStack {
                            DecisionBadge(decision: r.decision)
                            Spacer()
                            if let top = r.top { Text("\(Int((top.probability * 100).rounded()))%").font(.caption.monospacedDigit()) }
                        }
                        Text(headline(r)).font(.title3.bold())
                        let lead = "This is \(r.top?.phrase ?? "")."
                        Text(r.explanation.hasPrefix(lead) ? String(r.explanation.dropFirst(lead.count)).trimmingCharacters(in: .whitespaces) : r.explanation)
                            .font(.footnote).foregroundStyle(.secondary).lineLimit(3)
                    } else {
                        Text(model.learner.categories.isEmpty ? "Teach me a few things first, then point the camera at them."
                             : "Hold a thing inside the frame.").font(.subheadline)
                    }
                    Button {
                        if let frame = camera.latest { teach(frame) }
                    } label: { Label("Teach this", systemImage: "hand.point.up.left").frame(maxWidth: .infinity) }
                        .buttonStyle(.borderedProminent)
                        .disabled(camera.latest == nil)
                }
                .padding()
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18))
                .padding()
            }
        }
        .task {
            camera.start()
            running = true
            while running && !Task.isCancelled {
                if let frame = camera.latest { recognition = await model.glance(frame, box: Self.focus) }
                try? await Task.sleep(for: .milliseconds(500))
            }
        }
        .onDisappear { running = false; camera.stop() }
    }

    private func headline(_ r: Recognition) -> String {
        guard let top = r.top else { return "Something new" }
        switch r.decision {
        case .known: return "This is \(top.phrase)."
        case .novel: return "Something new"
        case .ambiguous where r.hypotheses.count > 1: return "\(top.label) or \(r.hypotheses[1].label)?"
        default: return "Maybe \(top.phrase)?"
        }
    }
}

/// The back camera, delivering the latest upright frame.
final class LiveCamera: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    @Published private(set) var latest: CGImage?
    let available = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) != nil
    private let queue = DispatchQueue(label: "live-camera")
    private let context = CIContext()
    private var configured = false
    private var last = Date.distantPast

    func start() {
        guard available else { return }
        queue.async { [self] in
            if !configured {
                guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                    let input = try? AVCaptureDeviceInput(device: device)
                else { return }
                session.beginConfiguration()
                session.sessionPreset = .hd1280x720
                if session.canAddInput(input) { session.addInput(input) }
                let output = AVCaptureVideoDataOutput()
                output.alwaysDiscardsLateVideoFrames = true
                output.setSampleBufferDelegate(self, queue: queue)
                if session.canAddOutput(output) { session.addOutput(output) }
                session.commitConfiguration()
                configured = true
            }
            session.startRunning()
        }
    }

    func stop() { queue.async { [self] in session.stopRunning() } }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard Date().timeIntervalSince(last) > 0.25, let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        last = Date()
        let upright = CIImage(cvPixelBuffer: buffer).oriented(.right)
        guard let image = context.createCGImage(upright, from: upright.extent) else { return }
        DispatchQueue.main.async { self.latest = image }
    }
}

struct LivePreview: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.layer.session = session
        view.layer.videoGravity = .resizeAspectFill
        return view
    }
    func updateUIView(_ view: PreviewView, context: Context) {}

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        override var layer: AVCaptureVideoPreviewLayer { super.layer as! AVCaptureVideoPreviewLayer }
    }
}
