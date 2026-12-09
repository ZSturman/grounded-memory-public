import CryptoKit
import Foundation

/// How the learner names and refers to categories. A port of `world/knowledge.py`: the same words
/// name the same category, with or without a plural "s" on the last word of four or more letters
/// ("kitchens" → kitchen), while "glass" and "glasses" stay apart. No taxonomy is predefined.
public enum Naming {
    /// Stable identity and display name of a teacher-named kind ("an analog clock" → analog clock).
    /// The identifier matches the Mac learner's, so memories describe the same categories.
    public static func concept(_ label: String) -> (id: String, name: String) {
        let collapsed = label.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let name = collapsed.replacingOccurrences(
            of: #"^(?:a|an|the|some)\s+"#, with: "", options: [.regularExpression, .caseInsensitive])
        var words = name.lowercased().split(separator: " ").map(String.init)
        if let last = words.last, last.count >= 4, last.hasSuffix("s"), !last.hasSuffix("ss") {
            words[words.count - 1] = String(last.dropLast())
        }
        return ("concept:" + String(key(words.joined(separator: " ")).prefix(24)), name)
    }

    /// sha256 of Python's `repr((text,))`, as `knowledge.key` computes it.
    static func key(_ text: String) -> String {
        let quote: Character = text.contains("'") && !text.contains("\"") ? "\"" : "'"
        var body = ""
        for ch in text {
            switch ch {
            case "\\": body += "\\\\"
            case "\n": body += "\\n"
            case "\t": body += "\\t"
            case "\r": body += "\\r"
            case quote: body += "\\" + String(ch)
            default: body.append(ch)
            }
        }
        let repr = "(\(quote)\(body)\(quote),)"
        return SHA256.hash(data: Data(repr.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    static func pluralLooking(_ name: String) -> Bool { name.hasSuffix("s") && !name.hasSuffix("ss") }

    /// How to refer to a category in a question: as the teacher did ("an analog clock"). Without that
    /// evidence no article is guessed: a plural-looking name is bare, anything else is quoted.
    public static func phrase(_ label: String, spoken: String? = nil) -> String {
        if let spoken, !spoken.isEmpty { return spoken }
        let name = label.trimmingCharacters(in: .whitespaces)
        if name.range(of: #"^(?:the|a|an|some)\s"#, options: [.regularExpression, .caseInsensitive]) != nil
            || pluralLooking(name)
        {
            return name
        }
        return "“\(name)”"
    }

    /// How to speak of a category in general: "claw hammers" when the teacher said "a claw hammer".
    public static func kinds(_ label: String, said: String? = nil) -> String {
        if let said, let first = said.split(separator: " ").first?.lowercased(), first == "a" || first == "an" {
            return plural(label)
        }
        if said != nil || pluralLooking(label.trimmingCharacters(in: .whitespaces)) { return label }
        return "“\(label.trimmingCharacters(in: .whitespaces))”"
    }

    public static func plural(_ word: String) -> String {
        if word.hasSuffix("s") { return word }
        return word + (["x", "ch", "sh"].contains(where: word.hasSuffix) ? "es" : "s")
    }

    /// How the teacher used a name: with an article ("an analog clock") or nil for the bare name.
    public static func spoken(_ text: String, label: String) -> String? {
        let plain = text.replacingOccurrences(of: "\u{2019}", with: "'")
        let pattern = #"\b(a|an|some)\s+"# + NSRegularExpression.escapedPattern(for: label) + #"\b"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: .caseInsensitive),
            let match = regex.firstMatch(in: plain, range: NSRange(plain.startIndex..., in: plain)),
            let article = Range(match.range(at: 1), in: plain)
        else { return nil }
        return "\(plain[article].lowercased()) \(label)"
    }

    /// The name inside a reply such as "It's a stapler" or "No — a mug".
    public static func name(from text: String) -> String {
        var t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        for prefix in [#"^(?:no|nope|yes|yeah)\b[\s,.—–-]*"#, #"^(?:it'?s|it is|that'?s|that is|this is|these are|they'?re)\s+"#] {
            t = t.replacingOccurrences(of: prefix, with: "", options: [.regularExpression, .caseInsensitive])
        }
        t = t.replacingOccurrences(of: #"[.!?]+$"#, with: "", options: .regularExpression)
        return t.trimmingCharacters(in: .whitespaces)
    }
}
