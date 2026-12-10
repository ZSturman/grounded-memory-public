import GroundedLearner
import GroundedVision
import PhotosUI
import SwiftUI

/// Show the learner a photo, point at a thing, and answer at most one question about it.
struct TeachView: View {
    @EnvironmentObject var model: LearnerModel
    @State private var pick: PhotosPickerItem?
    @State private var photo: LearnerModel.Photo?
    @State private var selected: CGRect?
    @State private var assessed: (view: Sight, recognition: Recognition)?
    @State private var working = false
    @State private var camera = false
    @State private var notice: String?
    @State private var undo: String?
    @State private var failed = false
    var incoming: Binding<CGImage?>?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    PlaceBar()
                    if let photo {
                        PhotoCanvas(photo: photo, selected: selected) { point in Task { await choose(at: point) } }
                        if working { ProgressView("Looking…") }
                        if let assessed {
                            if let selected, small(selected, in: photo.image) {
                                // Measured: at 40 px across, the learner names few things and asks instead.
                                Label("This thing is small in the photo. If I'm unsure, a closer photo usually helps.", systemImage: "arrow.up.left.and.arrow.down.right")
                                    .font(.footnote).foregroundStyle(.secondary)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            QuestionCard(view: assessed.view, recognition: assessed.recognition) { result, sighting in
                                failed = false
                                notice = result
                                undo = sighting
                                self.assessed = nil
                                selected = nil
                            }
                            .id(assessed.view.id)
                        } else if !working {
                            Text(photo.outlines.isEmpty ? "Tap the thing you want to teach." : "Tap an outlined thing, or anywhere else to point at it.")
                                .font(.footnote).foregroundStyle(.secondary)
                        }
                    } else {
                        intro
                    }
                    if let notice {
                        HStack(alignment: .firstTextBaseline) {
                            Label(notice, systemImage: failed ? "exclamationmark.triangle" : "checkmark.circle").font(.footnote)
                                .foregroundStyle(failed ? .red : .primary)
                            Spacer(minLength: 8)
                            if let undo {
                                // The teacher's own mistake: withdraw it. The record stays; its effect goes.
                                Button("Undo") {
                                    model.withdraw(undo)
                                    self.undo = nil
                                    self.notice = "Withdrawn. It stays in the log on this phone but no longer counts."
                                }
                                .font(.footnote.bold())
                                .accessibilityIdentifier("undo-teaching")
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12).background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12))
                    }
                    sources
                    #if DEBUG
                    testPhotos
                    #endif
                }
                .padding()
            }
            .navigationTitle("Teach")
            .onChange(of: pick) { _, item in Task { await load(item) } }
            .onChange(of: incoming?.wrappedValue) { _, image in
                if let image { Task { await open(image) }; incoming?.wrappedValue = nil }
            }
            .fullScreenCover(isPresented: $camera) {
                CameraPicker { image in camera = false; if let image { Task { await open(image) } } }.ignoresSafeArea()
            }
        }
    }

    /// Under about 100 pixels across, a region holds little detail for the encoder.
    private func small(_ box: CGRect, in image: CGImage) -> Bool {
        max(box.width * CGFloat(image.width), box.height * CGFloat(image.height)) < 100
    }

    private var intro: some View {
        VStack(spacing: 10) {
            Image(systemName: "sparkle.magnifyingglass").font(.system(size: 44)).foregroundStyle(.tint)
            Text("Teach me what things are").font(.title2.bold())
            Text("Take or choose a photo and tap a thing. I'll say what I think it is before you tell me, so every answer also tests what I've learned. Everything stays on this iPhone.")
                .multilineTextAlignment(.center).foregroundStyle(.secondary)
        }
        .padding(.vertical, 24)
    }

    private var sources: some View {
        HStack {
            Button { camera = true } label: { Label("Take photo", systemImage: "camera").frame(maxWidth: .infinity) }
                .buttonStyle(.borderedProminent)
                .disabled(!UIImagePickerController.isSourceTypeAvailable(.camera))
            PhotosPicker(selection: $pick, matching: .images) {
                Label("Choose photo", systemImage: "photo.on.rectangle").frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
        }
        .controlSize(.large)
    }

    #if DEBUG
    /// UI tests pass photo paths (GM_UITEST_PHOTOS, comma-separated) instead of driving the
    /// out-of-process system picker. Absent in release builds and when the variable is unset.
    @ViewBuilder private var testPhotos: some View {
        let paths = ProcessInfo.processInfo.environment["GM_UITEST_PHOTOS"]?.split(separator: ",").map(String.init) ?? []
        HStack {
            ForEach(Array(paths.enumerated()), id: \.offset) { i, path in
                Button("uitest-photo-\(i)") {
                    // On a physical iPhone the Mac path doesn't exist; Debug builds carry the trial photos.
                    let name = (path as NSString).lastPathComponent
                    let local = FileManager.default.fileExists(atPath: path) ? path
                        : Bundle.main.path(forResource: name, ofType: nil, inDirectory: "UITestPhotos")
                    if let local, let image = UIImage(contentsOfFile: local), let cg = ImageTools.upright(image) { Task { await open(cg) } }
                }
                .font(.system(size: 3))
                .opacity(0.05)
            }
        }
    }
    #endif

    private func load(_ item: PhotosPickerItem?) async {
        guard let item, let data = try? await item.loadTransferable(type: Data.self), let image = UIImage(data: data),
            let cg = ImageTools.upright(image)
        else { return }
        pick = nil
        await open(cg)
    }

    private func open(_ image: CGImage) async {
        working = true
        notice = nil
        undo = nil
        assessed = nil
        selected = nil
        photo = LearnerModel.Photo(image: image, outlines: [], scene: nil)
        let analyzed = await model.analyze(image)
        photo = analyzed
        working = false
        // One clear thing in view: start with it, as a teacher pointing at it would.
        if analyzed.outlines.count == 1, let only = analyzed.outlines.first {
            await assess(only.bbox)
        }
    }

    private func choose(at point: CGPoint) async {
        guard let photo, !working else { return }
        let box = Perception.outline(at: point, in: photo.outlines)?.bbox ?? Perception.box(around: point)
        await assess(box)
    }

    private func assess(_ box: CGRect) async {
        guard let photo else { return }
        working = true
        selected = box
        defer { working = false }
        do { assessed = try await model.assess(photo, box: box) } catch {
            failed = true
            undo = nil
            notice = "Couldn't look at that: \(error.localizedDescription) Try tapping a larger area."
        }
    }
}

/// The photo with outlined candidates. Taps report a normalized, top-left-origin point.
struct PhotoCanvas: View {
    let photo: LearnerModel.Photo
    let selected: CGRect?
    let onTap: (CGPoint) -> Void

    var body: some View {
        let aspect = CGFloat(photo.image.width) / CGFloat(photo.image.height)
        Image(decorative: photo.image, scale: 1)
            .resizable()
            .aspectRatio(aspect, contentMode: .fit)
            .overlay {
                GeometryReader { g in
                    ZStack(alignment: .topLeading) {
                        ForEach(photo.outlines) { o in
                            box(o.bbox, in: g.size).stroke(.white.opacity(0.8), style: StrokeStyle(lineWidth: 1.5, dash: [5, 4]))
                        }
                        if let selected {
                            box(selected, in: g.size).stroke(.tint, lineWidth: 3)
                        }
                    }
                    .frame(width: g.size.width, height: g.size.height, alignment: .topLeading)
                    .contentShape(Rectangle())
                    .onTapGesture(coordinateSpace: .local) { p in onTap(CGPoint(x: p.x / g.size.width, y: p.y / g.size.height)) }
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .accessibilityElement(children: .ignore)
            .accessibilityAddTraits(.isImage)
            .accessibilityLabel("Photo with \(photo.outlines.count) outlined things. Tap one to teach it.")
    }

    private func box(_ r: CGRect, in size: CGSize) -> Path {
        Path(roundedRect: CGRect(x: r.minX * size.width, y: r.minY * size.height, width: r.width * size.width, height: r.height * size.height),
             cornerRadius: 6)
    }
}

/// Which place the learner is in. Unknown is fine: observation never waits for it.
struct PlaceBar: View {
    @EnvironmentObject var model: LearnerModel
    @State private var adding = false
    @State private var name = ""
    @State private var kind = ""

    var body: some View {
        HStack {
            Image(systemName: "mappin.and.ellipse").foregroundStyle(.secondary)
            Menu {
                Button("Unknown place") { model.choosePlace(nil) }
                ForEach(model.learner.places, id: \.id) { p in Button(p.label) { model.choosePlace(p) } }
                Divider()
                Button("New place…") { adding = true }
            } label: {
                Text(model.place?.label ?? "Unknown place").font(.subheadline.bold())
                Image(systemName: "chevron.up.chevron.down").font(.caption)
            }
            Spacer()
        }
        .alert("Where are you?", isPresented: $adding) {
            TextField("Name, e.g. my kitchen", text: $name)
            TextField("Kind of place, e.g. a kitchen", text: $kind)
            Button("Save") {
                if !name.trimmingCharacters(in: .whitespaces).isEmpty { model.addPlace(name: name, kind: kind) }
                name = ""; kind = ""
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("The kind of place lets me use what I learned in one kitchen in another.")
        }
    }
}

/// What the learner thinks, and at most one question with the replies that fit it.
struct QuestionCard: View {
    @EnvironmentObject var model: LearnerModel
    let view: Sight
    let recognition: Recognition
    /// The message to show, and the sighting the reply recorded (to undo it).
    let done: (String, String?) -> Void
    @State private var naming = false
    @State private var correcting = false
    @State private var text = ""
    @State private var showWeights = false

    private var question: Question? { model.learner.question(for: recognition) }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline) {
                DecisionBadge(decision: recognition.decision)
                Spacer()
                if let top = recognition.top { Text("\(Int((top.probability * 100).rounded()))%").font(.caption.monospacedDigit()).foregroundStyle(.secondary) }
            }
            let headline = question?.text ?? "This is \(recognition.top?.phrase ?? "something I know")."
            Text(headline).font(.title3.bold())
            // The explanation opens with the same statement when the thing was recognized.
            Text(recognition.explanation.hasPrefix(headline) ? String(recognition.explanation.dropFirst(headline.count)).trimmingCharacters(in: .whitespaces) : recognition.explanation)
                .font(.subheadline).foregroundStyle(.secondary)
            DisclosureGroup("How I weighed it", isExpanded: $showWeights) { Weights(recognition: recognition) }
                .font(.footnote)
            if naming || correcting || question?.mode == .name {
                HStack {
                    TextField(correcting ? "What is it, then?" : "Its name, e.g. a stapler", text: $text)
                        .textFieldStyle(.roundedBorder)
                        .submitLabel(.done)
                        .onSubmit(submitName)
                        .accessibilityIdentifier("name-field")
                    Button("Teach", action: submitName).accessibilityIdentifier("teach-name").buttonStyle(.borderedProminent).disabled(text.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            } else {
                replies
            }
            HStack {
                Button("Not sure") { reply(.skip, "") }
                Spacer()
                if correcting || naming { Button("Cancel") { correcting = false; naming = false } }
            }
            .font(.footnote)
        }
        .padding()
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18))
    }

    @ViewBuilder private var replies: some View {
        let hs = recognition.hypotheses
        switch question?.mode {
        case .choose:
            HStack {
                Button(hs[0].label) { reply(.choose(hs[0].conceptID), hs[0].label) }
                Button(hs[1].label) { reply(.choose(hs[1].conceptID), hs[1].label) }
                Button("Neither") { correcting = true }
            }
            .buttonStyle(.bordered)
        case .identity:
            HStack {
                Button("Same one") { reply(.yes(sameAs: question?.identity), hs[0].label) }
                Button("Another one") { reply(.yes(sameAs: nil), hs[0].label) }
                Button("No") { correcting = true }
            }
            .buttonStyle(.bordered)
        case .confirm, .sameKind:
            HStack {
                Button("Yes") { reply(.yes(), hs[0].label) }.buttonStyle(.borderedProminent)
                Button("No") { correcting = true }.buttonStyle(.bordered)
            }
        case .name:
            EmptyView()
        case nil:
            // Recognized. Confirming adds this view as an example only if it shows something new; a
            // correction is a counterexample.
            HStack {
                Button("That's right") { reply(.yes(), hs[0].label) }.buttonStyle(.bordered)
                Button("That's wrong") { correcting = true }.buttonStyle(.bordered)
            }
        }
    }

    private func submitName() {
        let name = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return }
        let r: Reply = correcting ? .correct(name) : .name(name)
        reply(r, Naming.concept(Naming.name(from: name)).name)
    }

    private func reply(_ r: Reply, _ label: String) {
        let taught = model.teach(view, reply: r, recognition: recognition, question: question)
        done(model.describe(taught, label: label), taught.flatMap { $0.skipped ? nil : $0.sighting.id })
    }
}

struct DecisionBadge: View {
    let decision: Decision
    var body: some View {
        let (text, color): (String, Color) = switch decision {
        case .known: ("Recognized", .green)
        case .tentative: ("Checking", .orange)
        case .ambiguous: ("Two possibilities", .orange)
        case .similar: ("Looks similar", .purple)
        case .novel: ("New to me", .blue)
        }
        Text(text).font(.caption.bold()).padding(.horizontal, 8).padding(.vertical, 3)
            .background(color.opacity(0.18), in: Capsule()).foregroundStyle(color)
    }
}

/// Every candidate's probability and the evidence for and against it.
struct Weights: View {
    let recognition: Recognition
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(recognition.hypotheses, id: \.conceptID) { h in
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text(h.label).bold()
                        Spacer()
                        Text(String(format: "%.0f%%", h.probability * 100)).monospacedDigit()
                    }
                    ProgressView(value: h.probability)
                    Text(String(format: "similarity %.2f (%@) · appearance %+.1f · context %+.1f", h.appearance.similarity,
                                h.appearance.words, h.appearance.logLR, h.contextLogLR))
                        .foregroundStyle(.secondary)
                    if let c = h.counter, c.logLR < -0.01 {
                        Text(String(format: "counterexample %+.1f (taught as %@)", c.logLR, c.taughtAs.joined(separator: ", "))).foregroundStyle(.secondary)
                    }
                }
            }
            Text(String(format: "Something new: %.0f%%. Probabilities show how the evidence balances, not calibrated certainty.", recognition.novel * 100))
                .foregroundStyle(.secondary)
        }
        .padding(.top, 4)
    }
}

/// The system camera, for a single still.
struct CameraPicker: UIViewControllerRepresentable {
    let done: (CGImage?) -> Void

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ controller: UIImagePickerController, context: Context) {}
    func makeCoordinator() -> Coordinator { Coordinator(done: done) }

    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let done: (CGImage?) -> Void
        init(done: @escaping (CGImage?) -> Void) { self.done = done }
        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            done((info[.originalImage] as? UIImage).flatMap { ImageTools.upright($0) })
        }
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { done(nil) }
    }
}
