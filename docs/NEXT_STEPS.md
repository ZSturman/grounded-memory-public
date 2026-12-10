# Next steps

## December 10, 2026 — physical iPhone validation

- **Done:** a Debug-only in-app self-test (`DeviceSelfTest`, launched with `devicectl`) ran the trial photos on an iPhone 16 Pro Max: every outcome matched the Mac, the never-taught kettle was asked about, Undo held, memory survived a relaunch; speed and memory were measured. The reliability suite gained a far-away condition (2 of 18 named, none wrongly), and the app now suggests a closer photo for small things. Loop-screen wording, decision codes in What I know and error display were fixed after screenshot review.
- **Open:** camera, Live mode and touch interaction on the phone (XCUITest on the device needs Face ID approval); recalibrating the related-kind weight on a household photo set.

## December 9, 2026 — on-device learner reliability

- **Done:** repeated confirmations are stored as passed tests rather than examples; calibration counts independent things, not photos; recognition asks whether a whole category agrees; "something else" allows for related kinds. Results and limits: docs/ON_DEVICE.md.
- **Open:** fine-grained and overlapping labels in cluttered scenes (23 of 145 holdout objects named wrongly); a physical-iPhone camera session; importing an exported phone log into the Mac learner.


Snapshot prepared November 12, 2026.

## Current state

Research implementation. Supplied perception adapters target Apple Silicon/macOS; the project is not a general-purpose trained robot mind. Physical iPhone acceptance and recognition calibration remain outstanding. Model provisioning downloads optional weights.

## Validation

PASS: 34 world-model and API tests. Model loading and physical sensing were not exercised.

Publication checks: the exact Git tree and its new history are scanned locally with Gitleaks before the repository becomes public. Reviewed scanner exceptions are restricted to synthetic fixture secrets, an invalid test token, a browser preference name and the published NIST AES test vector. Private histories are not included.

## Next action

Follow the README quick start, run the documented focused tests, then use isolated inputs for a manual walkthrough. Real hardware, release signing, background behavior and live-server compatibility are outside this publication check.
