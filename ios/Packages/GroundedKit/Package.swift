// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "GroundedKit",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "GroundedKit", targets: ["GroundedKit"]),
        .library(name: "GroundedLearner", targets: ["GroundedLearner"]),
        .library(name: "GroundedVision", targets: ["GroundedVision"]),
    ],
    targets: [
        .target(name: "GroundedKit"),
        // The V1 learner (recognition, teaching, the test → teach → validate loop). Pure Swift: runs on
        // the iPhone with no server, and on the Mac for trials and parity tests.
        .target(name: "GroundedLearner"),
        // On-device perception with Apple Vision: feature prints and foreground instance outlines.
        .target(name: "GroundedVision", dependencies: ["GroundedLearner"]),
        .testTarget(name: "GroundedKitTests", dependencies: ["GroundedKit"]),
        .testTarget(
            name: "GroundedLearnerTests", dependencies: ["GroundedLearner"],
            resources: [.copy("Fixtures")]),
    ]
)
