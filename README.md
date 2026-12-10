# Grounded Memory

A local experience-driven world model that learns sensory patterns, asks questions and revises beliefs while preserving evidence.

**Status: work in progress.** Research implementation. Supplied perception adapters target Apple Silicon/macOS; the project is not a general-purpose trained robot mind.

- **Implemented and tested:** the Mac world model and console; the V1 learner (recognize, ask, teach, correct, withdraw) on the iPhone with no server, and the test → teach → validate loop. Checked by Python and Swift tests, a parity fixture shared by the Python, Swift and TypeScript versions, real-photo trials, and an automated simulator run of the app.
- **Experimental:** deciding that something is new. It is measured on a few dozen licensed photos, not calibrated, and still names fine-grained look-alikes wrongly in cluttered scenes.
- **Verified on a physical iPhone (16 Pro Max), with the licensed trial photos:** the same recognition outcome as the Mac on all 36 photos, Vision outlines, reinforcement, a correction, Undo and memory after relaunch; about 53 ms per view, with Core ML planning the model on the Neural Engine. See docs/ON_DEVICE.md.
- **Not yet verified:** taking photos with the iPhone camera, Live mode, and tapping through the interface on the phone (the interface is tested on the simulator). Model provisioning downloads optional weights; the apps never download models at runtime.

[Project portfolio](https://zacharysturman.com/projects/grounded-memory)

## Quick start

```sh
make setup
make doctor
```

## Usage

```sh
make dev
```

## How it works

A Python/FastAPI runtime orders observations and persists evidence, teaching and revisable beliefs. A Next.js console reviews the learning process; a paired iPhone supplies sensory input. Collection and experimental evaluation use a separate ledger.

## The learner on the iPhone

The iPhone app runs recognition, teaching and validation on the device: DINOv2-small converted to Core ML (`make ios-model`, not committed), Apple Vision outlines, and the Swift learner in `ios/Packages/GroundedKit` (`GroundedLearner`, `GroundedVision`). Design, measurements and limits are in [On-device learner](docs/ON_DEVICE.md).

```sh
swift test --package-path ios/Packages/GroundedKit          # parity with the Python reference + behaviour
make recognition-trials ARGS=--fetch                         # once: licensed trial photos (docs/TEST_IMAGES.json)
swift run -c release --package-path ios/Tools/LearnerTrials LearnerTrials . --dinov2 --suite   # reliability suite
```

## Testing

```sh
.venv/bin/python -m pytest tests/test_world.py tests/test_world_api.py -q
```

See [validation and next steps](docs/NEXT_STEPS.md) for the checks performed on this snapshot. Automated fixture tests do not establish physical-device compatibility.

## Configuration and privacy

This is a curated source snapshot, published November 12, 2026 and refreshed December 9, 2026. Configure your own endpoints, credentials and signing identities. Private development history, local environment files, personal recordings, runtime databases, signing materials and deployment automation are excluded. Deployment and device installation are explicit operator actions.

## Further reading

- [World Model](docs/WORLD_MODEL.md)
- [Sensors](docs/SENSORS.md)
- [Pipeline](docs/PIPELINE.md)
- [Applications](docs/APPLICATIONS.md)
- [Phone](docs/PHONE.md)
- [On-device learner](docs/ON_DEVICE.md)
- [Recognition](docs/RECOGNITION.md)

## License and attribution

Existing licenses and third-party notices apply to the files they cover. Publication of this snapshot does not grant a new license to original material; no additional license is granted where none is supplied.
