import GroundedLearner
import SwiftUI

/// What I know: every learned category with its examples, where it was seen and what it is not.
struct KnowledgeView: View {
    @EnvironmentObject var model: LearnerModel

    var body: some View {
        NavigationStack {
            let categories = model.learner.categories
            List {
                if categories.isEmpty {
                    ContentUnavailableView("Nothing learned yet", systemImage: "brain",
                                           description: Text("Teach me a thing and it appears here with every example you gave."))
                }
                ForEach(categories) { c in
                    NavigationLink { CategoryDetail(category: c) } label: {
                        HStack(spacing: 12) {
                            Thumbnail(image: model.asset(c.assets.last))
                            VStack(alignment: .leading, spacing: 2) {
                                Text(c.label).font(.headline)
                                Text("\(c.examples) example\(c.examples == 1 ? "" : "s") · \(c.individuals) individual\(c.individuals == 1 ? "" : "s")"
                                     + (c.confirmations > 0 ? " · \(c.confirmations) confirmed" : ""))
                                    .font(.footnote).foregroundStyle(.secondary)
                                if !c.notConfusedWith.isEmpty {
                                    Text("Looks like, but is not: \(c.notConfusedWith.joined(separator: ", "))").font(.caption).foregroundStyle(.orange)
                                }
                            }
                        }
                    }
                }
                if !model.learner.places.isEmpty {
                    Section("Places") {
                        ForEach(model.learner.places, id: \.id) { p in
                            VStack(alignment: .leading) {
                                Text(p.label)
                                let kinds = p.kinds.map(model.learner.memory.label).filter { $0.caseInsensitiveCompare(p.label) != .orderedSame }
                                if !kinds.isEmpty { Text("a " + kinds.joined(separator: ", ")).font(.caption).foregroundStyle(.secondary) }
                            }
                        }
                    }
                }
            }
            .navigationTitle("What I know")
            .id(model.version)
        }
    }
}

struct CategoryDetail: View {
    @EnvironmentObject var model: LearnerModel
    let category: CategorySummary

    var body: some View {
        let sightings = model.learner.memory.sightings.filter { $0.concepts.contains(category.id) || $0.negativeFor.contains(category.id) }
        List {
            Section("Where I've seen it") {
                ForEach(category.places.sorted { $0.value > $1.value }, id: \.key) { place, count in
                    LabeledContent(place, value: "\(count) of \(category.examples)")
                }
            }
            Section {
                ForEach(sightings.reversed(), id: \.id) { s in
                    HStack(spacing: 12) {
                        Thumbnail(image: model.asset(s.asset))
                        VStack(alignment: .leading, spacing: 2) {
                            if s.negativeFor.contains(category.id) {
                                Text("Not \(category.label): \(s.concepts.map(model.learner.memory.label).joined(separator: ", ").ifEmpty("something else"))")
                                    .font(.subheadline).foregroundStyle(.orange)
                            } else {
                                Text(s.basis == Sighting.confirmed ? "Confirmed (a passed test, not a new example)"
                                     : s.exception ? "Taught here as an exception" : "Taught").font(.subheadline)
                            }
                            if let before = s.before {
                                Text(beforeWords(before.decision, before.top.map(model.learner.memory.label)))
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            if s.withdrawn { Text("Withdrawn — kept in history, no longer used").font(.caption).foregroundStyle(.red) }
                        }
                    }
                    .swipeActions {
                        if !s.withdrawn { Button("Withdraw", role: .destructive) { model.withdraw(s.id) } }
                    }
                }
            } header: {
                Text("Evidence")
            } footer: {
                Text("Swipe to withdraw a teaching. It stays in the log on this phone; only its effect on recognition is removed.")
            }
        }
        .navigationTitle(category.label)
    }
}

struct Thumbnail: View {
    let image: UIImage?
    var body: some View {
        Group {
            if let image { Image(uiImage: image).resizable().scaledToFill() } else { Image(systemName: "photo").foregroundStyle(.secondary) }
        }
        .frame(width: 52, height: 52)
        .background(.quaternary)
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

extension String {
    func ifEmpty(_ fallback: String) -> String { isEmpty ? fallback : self }
}

/// What the learner said before the teacher replied, in the words the Teach card uses.
func beforeWords(_ decision: Decision, _ guess: String?) -> String {
    guard let guess else { return "Before you answered: new to me" }
    switch decision {
    case .known: return "Before you answered: recognized as \(guess)"
    case .tentative: return "Before you answered: checking, \(guess)?"
    case .ambiguous: return "Before you answered: two possibilities, \(guess) first"
    case .similar: return "Before you answered: looks similar to \(guess)"
    case .novel: return "Before you answered: new to me"
    }
}
