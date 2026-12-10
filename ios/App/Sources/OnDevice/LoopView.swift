import Charts
import GroundedLearner
import SwiftUI

/// The learning loop, measured: every teaching is first a test, memory is validated on held-out
/// individuals every few teachings, and a decision policy changes only through the regression gate.
struct LoopView: View {
    @EnvironmentObject var model: LearnerModel
    @State private var confirmReset = false

    var body: some View {
        NavigationStack {
            let trials = model.trials
            let familiar = trials.filter(\.familiar)
            List {
                Section {
                    LoopDiagram()
                } footer: {
                    Text("Test: I answer before you teach me. Teach: your reply becomes evidence. Validate: every \(LearnerModel.validationInterval) teachings, I re-test myself on things held out of memory and change how sure I must be only if that names more without new confident mistakes.")
                }
                Section("Test — before each teaching") {
                    if familiar.count < 2 {
                        Text("Teach a few things twice; each later teaching scores what I already knew.").foregroundStyle(.secondary)
                    } else {
                        LearningCurve(trials: familiar)
                            .frame(height: 180)
                        let t = Loop.tally(trials)
                        LabeledContent("Named correctly without asking", value: "\(t[.namedCorrectly])")
                        LabeledContent("Asked, with the right kind first", value: "\(t[.askedRightFirst])")
                        LabeledContent("Named wrongly without asking", value: "\(t[.confidentError])")
                        LabeledContent("Something new, and I asked", value: "\(t[.newAndAsked])")
                    }
                }
                Section("Validate — held-out individuals") {
                    if let run = model.learner.runs.last {
                        ValidationTable(run: run, deployed: model.learner.policy.name)
                        Text(run.reason).font(.footnote)
                        Text("\(run.views) views of \(run.individuals) individuals in \(run.categories) kinds, \(run.folds) folds · \(run.time.formatted(date: .abbreviated, time: .shortened))")
                            .font(.caption).foregroundStyle(.secondary)
                    } else {
                        Text("Validation starts after \(Loop.minimumViews) taught views of at least \(Loop.minimumCategories) kinds.").foregroundStyle(.secondary)
                    }
                    Button(model.validating ? "Validating…" : "Validate now") { model.validate() }.disabled(model.validating)
                    if let note = model.lastDeployment, note != model.learner.runs.last?.reason {
                        Text(note).font(.footnote).foregroundStyle(.secondary)
                    }
                }
                Section {
                    let p = model.learner.policy
                    LabeledContent("Setting in use", value: p.name)
                    LabeledContent("Names without asking when", value: "≥ \(Int(p.known * 100))% sure, \(Int(p.knownMargin * 100)) points ahead of the next guess")
                    if model.learner.runs.count > 1 {
                        Chart(model.learner.runs) { run in
                            if let t = run.results[run.chosen] {
                                LineMark(x: .value("Run", run.time), y: .value("Named correctly", t.coverage)).foregroundStyle(by: .value("Measure", "named correctly"))
                                LineMark(x: .value("Run", run.time), y: .value("Confident errors", t.errorRate)).foregroundStyle(by: .value("Measure", "confident errors"))
                            }
                        }
                        .chartYScale(domain: 0...1)
                        .frame(height: 140)
                    }
                } header: {
                    Text("How sure I must be")
                } footer: {
                    Text("Validation compares the settings above on held-out views and switches only if another names more of them without new confident mistakes.")
                }
                Section {
                    let d = model.diagnostics
                    LabeledContent("Model load", value: d.modelLoad.map { String(format: "%.0f ms", $0 * 1000) } ?? "—")
                        .accessibilityIdentifier("diag-model")
                    LabeledContent("Memory load", value: String(format: "%.0f ms, %d events", d.memoryLoad * 1000, d.events))
                    LabeledContent("Features per view (median)", value: d.perception.isEmpty ? "after the next photo" : String(format: "%.0f ms", median(d.perception) * 1000))
                        .accessibilityIdentifier("diag-features")
                    LabeledContent("Recognition (median)", value: d.recognition.isEmpty ? "after the next photo" : String(format: "%.1f ms", median(d.recognition) * 1000))
                    LabeledContent("Memory in use", value: String(format: "%.0f MB", d.footprintMB))
                        .accessibilityIdentifier("diag-memory")
                } header: {
                    Text("Speed on this iPhone")
                } footer: {
                    Text("Measured since the app opened. The first launch after installing includes compiling the model for this iPhone.")
                }
                Section {
                    LabeledContent("Encoder", value: model.encoderDescription)
                    if let store = model.store {
                        ShareLink(item: store.exportLog(), preview: SharePreview("Grounded Memory teaching log")) {
                            Label("Export teaching log", systemImage: "square.and.arrow.up")
                        }
                    }
                    Button("Start over…", role: .destructive) { confirmReset = true }
                } header: {
                    Text("On this iPhone")
                } footer: {
                    Text("Learning, testing and validation run entirely on this iPhone. The exported log replays on another learner; nothing is uploaded.")
                }
                if let error = model.error { Section { Text(error).foregroundStyle(.red) } }
            }
            .navigationTitle("Learning loop")
            .id(model.version)
            .confirmationDialog("Archive memory and start over?", isPresented: $confirmReset, titleVisibility: .visible) {
                Button("Archive and start over", role: .destructive) { model.reset() }
            } message: {
                Text("The current log is kept on this phone beside the new one.")
            }
        }
    }
}

struct LoopDiagram: View {
    var body: some View {
        HStack(spacing: 6) {
            step("Test", "eye")
            Image(systemName: "arrow.right").foregroundStyle(.secondary)
            step("Teach", "hand.point.up.left")
            Image(systemName: "arrow.right").foregroundStyle(.secondary)
            step("Validate", "checkmark.seal")
            Image(systemName: "arrow.uturn.left").foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 6)
    }

    private func step(_ title: String, _ icon: String) -> some View {
        VStack(spacing: 4) {
            Image(systemName: icon).font(.title3).foregroundStyle(.tint)
            Text(title).font(.caption.bold())
        }
        .frame(maxWidth: .infinity)
    }
}

/// Rolling share of familiar views whose first guess was right, and of those named without asking.
struct LearningCurve: View {
    let trials: [Trial]
    var body: some View {
        let window = max(3, min(10, trials.count / 3))
        let points = trials.indices.map { i -> (Int, Double, Double) in
            let slice = trials[max(0, i - window + 1)...i]
            let first = Double(slice.filter { $0.outcome == .namedCorrectly || $0.outcome == .askedRightFirst }.count) / Double(slice.count)
            let named = Double(slice.filter { $0.outcome == .namedCorrectly }.count) / Double(slice.count)
            return (i + 1, first, named)
        }
        Chart {
            ForEach(points, id: \.0) { p in
                LineMark(x: .value("Teaching", p.0), y: .value("Share", p.1)).foregroundStyle(by: .value("Measure", "first guess right"))
                LineMark(x: .value("Teaching", p.0), y: .value("Share", p.2)).foregroundStyle(by: .value("Measure", "named without asking"))
            }
            ForEach(Array(trials.enumerated()).filter { $0.element.outcome == .confidentError }, id: \.offset) { i, _ in
                PointMark(x: .value("Teaching", i + 1), y: .value("Share", 0)).foregroundStyle(.red).symbol(.cross)
            }
        }
        .chartYScale(domain: 0...1)
        .chartYAxis { AxisMarks(format: FloatingPointFormatStyle<Double>.Percent()) }
        .accessibilityLabel("Learning curve over \(trials.count) familiar views")
    }
}

struct ValidationTable: View {
    let run: ValidationRun
    let deployed: String
    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
            GridRow {
                Text("Setting").bold(); Text("Named ✓").bold(); Text("Wrong").bold(); Text("Right 1st").bold()
            }
            .font(.caption)
            ForEach(Loop.candidates, id: \.name) { p in
                if let t = run.results[p.name] {
                    GridRow {
                        Text(p.name + (p.name == deployed ? " •" : ""))
                        Text("\(t[.namedCorrectly])")
                        Text("\(t[.confidentError])").foregroundStyle(t[.confidentError] > 0 ? .red : .primary)
                        Text("\(t[.askedRightFirst])")
                    }
                    .font(.footnote.monospacedDigit())
                }
            }
        }
    }
}

private func median(_ x: [Double]) -> Double { x.sorted()[x.count / 2] }
