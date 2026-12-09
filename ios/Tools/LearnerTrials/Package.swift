// swift-tools-version:5.10
import PackageDescription

// Runs the on-device learner (GroundedLearner + Apple Vision) on the licensed photos in
// docs/TEST_IMAGES.json, on this Mac, with the same scripted teacher as scripts/recognition_trials.py.
let package = Package(
    name: "LearnerTrials",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "../../Packages/GroundedKit")],
    targets: [
        .executableTarget(
            name: "LearnerTrials",
            dependencies: [
                .product(name: "GroundedLearner", package: "GroundedKit"),
                .product(name: "GroundedVision", package: "GroundedKit"),
            ])
    ]
)
