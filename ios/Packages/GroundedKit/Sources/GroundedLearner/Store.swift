import Foundation

/// Durable, append-only memory on this device: one JSON event per line in `events.jsonl`, plus the
/// cropped views the teacher answered about in `assets/`. Nothing is rewritten; a torn last line
/// from an interrupted write is skipped on load and the rest of the log is kept.
public final class LearnerStore {
    public let root: URL
    public var assets: URL { root.appendingPathComponent("assets", isDirectory: true) }
    var log: URL { root.appendingPathComponent("events.jsonl") }
    private let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.dateEncodingStrategy = .iso8601
        e.outputFormatting = [.sortedKeys]
        return e
    }()
    private let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601
        return d
    }()

    public init(root: URL) throws {
        self.root = root
        try FileManager.default.createDirectory(at: assets, withIntermediateDirectories: true)
    }

    /// The default location: Application Support/Grounded Memory.
    public static func standard() throws -> LearnerStore {
        let base = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        return try LearnerStore(root: base.appendingPathComponent("Grounded Memory", isDirectory: true))
    }

    public func load() -> (events: [Event], skipped: Int) {
        guard let data = try? Data(contentsOf: log) else { return ([], 0) }
        var events: [Event] = []
        var skipped = 0
        for line in data.split(separator: UInt8(ascii: "\n")) where !line.isEmpty {
            if let event = try? decoder.decode(Event.self, from: Data(line)) { events.append(event) } else { skipped += 1 }
        }
        return (events, skipped)
    }

    public func append(_ event: Event) throws {
        var line = try encoder.encode(event)
        line.append(UInt8(ascii: "\n"))
        if !FileManager.default.fileExists(atPath: log.path) {
            try line.write(to: log, options: .atomic)
            return
        }
        let handle = try FileHandle(forWritingTo: log)
        defer { try? handle.close() }
        try handle.seekToEnd()
        try handle.write(contentsOf: line)
        try handle.synchronize()
    }

    /// Save a cropped view and return its asset name.
    public func saveAsset(_ data: Data, ext: String = "jpg") throws -> String {
        let name = UUID().uuidString + "." + ext
        try data.write(to: assets.appendingPathComponent(name), options: .atomic)
        return name
    }

    public func assetURL(_ name: String) -> URL { assets.appendingPathComponent(name) }

    /// The whole log, for export to another learner (the Mac, or another phone).
    public func exportLog() -> URL { log }

    /// Start over. The previous log is kept beside the new one, never deleted.
    public func archiveAndReset() throws -> URL? {
        guard FileManager.default.fileExists(atPath: log.path) else { return nil }
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
        let archived = root.appendingPathComponent("events-\(stamp).jsonl")
        try FileManager.default.moveItem(at: log, to: archived)
        return archived
    }
}
