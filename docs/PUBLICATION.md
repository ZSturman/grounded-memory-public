# Public source snapshot

Published November 12, 2026 from reviewed current source. This repository has independent public history and does not contain the private development Git history.

PASS: 34 world-model and API tests. Model loading and physical sensing were not exercised.

Run the README test commands after installing dependencies. Keep real hardware, live endpoints, personal data and release signing outside fixture checks.

For a UI screenshot, run the documented demo/simulator workflow with synthetic input, capture only the application window, review it for personal details and save it as `docs/images/demo.png`. No personal screenshots or recordings were exported for this publication.

## Refresh — December 9, 2026

Adds the on-device learner (Swift recognition, teaching and loop; Core ML/Vision perception; the iPhone app's Teach, Live, What I know and Loop screens), the Python recognition modules it is checked against, the shared parity fixture, the real-photo trial and reliability-suite tool, and the simulator UI test. Code files were refreshed from current source; this README, AGENTS.md and NEXT_STEPS.md remain curated. Signing team IDs are placeholders.

PASS on this snapshot: 193 Python tests (one Whisper transcription test needs a downloaded model and was excluded); GroundedKit Swift tests, including parity with the Python reference on 56 probe views. Real-photo results require the licensed photos (`make recognition-trials ARGS=--fetch`). The physical-iPhone camera path was not exercised.
