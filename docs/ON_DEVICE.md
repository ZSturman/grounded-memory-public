# The learner on the iPhone

Version 0.3.0 runs the V1 learner — what things are, recognized with stated uncertainty, taught by corrections — **entirely on the iPhone**. Nothing is uploaded and no model is downloaded at runtime. A paired Mac is optional: the **Mac** tab keeps the full world console (audio, video replay, SAM outlines, the reviewed collection → deployment workflow).

## What runs where

| Piece | Where | Code |
|---|---|---|
| Recognition, teaching, memory | iPhone, pure Swift | `ios/Packages/GroundedKit/Sources/GroundedLearner` |
| Features | DINOv2-small converted to Core ML (the Mac learner's encoder), planned on the iPhone's Neural Engine (312 of 314 operations, measured on an iPhone 16 Pro Max), or Apple's Vision feature print if the model is not bundled | `GroundedVision/DINOv2.swift`, `Perception.swift` |
| Outlines | Vision foreground-instance masks; objectness saliency, then pointing, as fallbacks | `GroundedVision/Perception.swift` |
| Test → teach → validate loop | iPhone, background task every 5 teachings | `GroundedLearner/Loop.swift`, `ios/App/Sources/OnDevice` |
| Model conversion, parity fixture, real-photo trials | Mac, developer side | `scripts/convert_dinov2_coreml.py`, `scripts/export_learner_fixture.py`, `ios/Tools/LearnerTrials` |

Nothing needed heavy off-device processing: DINOv2-small is 22 M parameters (41 MB at fp16) and recognition is nearest-example retrieval over a few hundred vectors. What the phone does *not* do is what the Mac console does beyond V1: SAM 2.1 outlines, Whisper, environmental audio, place localization from motion, neighbour/relation context, and LM Studio readings.

## The loop

1. **Test.** Before every reply, the learner's recognition is recorded with the sighting (`Sighting.before`). This is prequential (test-then-train) evaluation: every view is out-of-sample when it is scored. The Loop tab plots the rolling share of first guesses that were right and of views named without asking, and marks every confident error.
2. **Teach.** The reply becomes immutable evidence: an example, a sighting with its place and surroundings, and for a correction a counter-sighting and *distinct from*. Teaching never edits earlier records; withdrawing one keeps it in the log and removes only its effect.
3. **Validate.** Every 5 teachings (or on demand), individuals are split into 5 folds; each fold's views are recognized by a learner rebuilt without those individuals' examples, sightings and counter-sightings. A held-out individual whose kind has no other individual tests whether the learner asks instead of naming something it was never taught.
4. **Deploy.** Three decision policies are scored on the same folds (`reference` 0.9/0.5 — the Mac's — `cautious` 0.95/0.6, `eager` 0.8/0.4). The gate deploys a different one only if it makes fewer confident errors at a cost of at most two correct namings, or names at least two more held-out views with no more confident errors. Every run and deployment is appended to the log.

Validation picks among three fixed policies on the same folds it reports, so its numbers are slightly optimistic; the prequential curve is the untouched measure.

## Reinforcing versus learning something new (December 2026)

Confirming recognized photos used to store each one as a new example of a new individual. In the portfolio replay the first electric kettle (never taught) was then named a mug. The cause, measured with `LearnerTrials --debug`: after the confirmations, the learner's estimate of how similar *different* kinds are came from three mutually unrelated kinds (0.03 ± 0.09), weighted by 25 photos. A kettle at 0.45 to its nearest mug looked impossible as "something else", so the appearance evidence hit its cap (+8). The novelty prior was not the cause: it is floored at 0.15.

Four changes, made identically in `world/recognition.py`, `Recognizer.swift`/`Snapshot.swift`/`Learner.swift` and the portfolio's `learner.ts` (parity fixture regenerated):

1. **Reinforcement is a passed test, not an example.** "Yes" to a view whose nearest example of the named category is as similar as two views of one thing (≥ instance mean − 2 sd) adds no example and no individual. It is kept as a sighting with basis `confirmed`, counted in the prequential record but not in context counts. "Another one" (the teacher saying it is a different individual) is still new information. Mac teaching is unchanged; it already asks whether a matching individual is the same one.
2. **Evidence counts independent things.** Calibration samples are weighted so that each pair of individuals counts once. The weight against the prior is the number of individuals (same kind) or pairs of kinds (different kinds), not of photos.
3. **The category must agree.** Appearance evidence models the nearest example and the nearest example of *another* individual of the category as the top two of n comparisons, with each category's own spread shrunk toward the pooled one. A view resembling one mug but none of the others gains less.
4. **"Something else" includes related kinds.** Similarity to a different kind is a mixture: the learned spread of unrelated kinds, plus related kinds at 0.21 ± 0.13 with weight 0.37. The mixture was fitted on the object-discovery **development** split (1,529 pairs, 28 labels; two parts fit far better than one: ΔBIC 349). That split is clothing-heavy, so 0.37 is its mix of kinds, not a property of every home. It was not tuned on the trial photos: trial results with weights 0.1–0.37 were inspected, and the measured value was kept.

No decision threshold changed.

## Evidence

**Parity with the Python reference.** `scripts/export_learner_fixture.py` teaches a generated world to the real `WorldEngine` with the scripted teacher and dumps the raw memory plus `recognize` output for 56 probe views at four checkpoints. `ParityTests` (Swift) and the portfolio's `grounded-memory-learner.test.mjs` (TypeScript) rebuild memory and match every decision, hypothesis order, probability, appearance/context/counter log-likelihood ratio, identity state and first-here flag to 1e-5.

**Core ML conversion.** The converted DINOv2 output has cosine 0.99994 with PyTorch fp32 on the same input (`make ios-model`).

**Reliability suite** (`make ios-suite`; report `build/ios-trials/suite-dinov2.md`, the learner before these changes in `build/ios-trials/suite-dinov2-baseline.md`). The licensed photos of `docs/TEST_IMAGES.json`, DINOv2 Core ML features on this Mac, fixed orders and the scripted teacher. Training and evaluation photos are separate: held-out individuals are never taught, and never-taught kinds are only shown. Conditions are synthetic edits of the same photos, so they test invariance to those edits, not to new photographs.

| Measure | Before | After |
|---|---|---|
| Never-taught kinds named wrongly (12 photos × 12 conditions, teacher confirmed what was recognized) | 27 | **0** |
| Same, teacher only answered questions (memory sparse: 2 mugs), original photos | 1 | 2 |
| Held-out individuals named correctly, per condition (of 18; lighting, tilt, mirror, framing, cut-outs) | 9–15 | **11–17** |
| Named wrongly in those conditions | 0 | 0 |
| Far away (each crop reduced to 40 px across, added 10 December): held-out individuals named / wrong (of 18) | — | 2 / 0 |
| Correct namings after 25 confirmations of one mug (30 probes) | 25 → 8 | **28 → 28** |
| Held-out photos named after correcting the learner's mistakes (of 18) | 15 → 14 | **16 → 18** |
| Kinds never corrected, named before → after corrections | 12 → 9 | **8 → 8** |
| A teacher's mistake withdrawn restores every recognition exactly | yes | yes |
| A reopened learner (append-only log) gives identical recognitions on every view (216 with the far-away condition) | yes | yes |

**Trials as photos arrive** (`make ios-trials ARGS=--dinov2`, add `--confirm` for a teacher who also confirms recognized photos; reports `build/ios-trials/report-dinov2*.md`, earlier learner in `report-dinov2*-baseline.md`):

| | Before | After |
|---|---|---|
| Categories, teacher answers: named / wrong (30 familiar) | 29 / 0 | 23 / 0 |
| Categories, teacher confirms: named / wrong | 27 / 1 (kettle as mug) | 25 / 0 |
| Look-alike rolls with place and surroundings, answers: named / wrong (21 familiar) | 7 / 0 | 9 / 0 |
| Same, teacher confirms | 7 / 1 | 9 / 0 |
| Vision feature print fallback, categories: named / wrong | 1 / 0 | 7 / 0 |

The cost is coverage: with sparse memory the learner asks more (23 of 30 named instead of 29).

**Do confirmations improve later recognition?** Only when they carry new information, by design. Confirming a view that repeats a taught one changes nothing that later recognitions use (28 → 28 correct namings after 25 confirmations). Confirming a view that looks different adds an example: the confirming teacher's learner names 25 of 30 familiar photos against 23 for the teacher who only answers, with no confident errors either way; on the look-alike rolls both name 9. One trial pair shows where the similarity rule draws the line: two different claw hammers whose features match at 0.79 were treated as the same view (the threshold with default calibration is 0.76), so confirming the second added no new hammer.

**Related-kind weight not recalibrated.** Recalibrating it needs many labelled pairs of related kinds. The local Mac memory holds six labelled household objects, one view each, and no other household photos with labels were available. The development-split value (0.37, fitted on 1,529 pairs) is kept until a household set exists (see *On a physical iPhone*, step 8).

**Independent check** (`LearnerTrials --dinov2 --holdout`, run once after the design was fixed; `build/ios-trials/holdout-dinov2.md`). The frozen object-discovery holdout: 24 cluttered Open Images photos, 145 masked objects of 63 labels, never used for design. With the teacher also confirming, wrong namings of never-taught kinds fell from 15 to 12 and correct namings rose from 18 to 20. It still named 23 objects wrongly, mostly overlapping or fine-grained labels: dress as clothing, coffee as tea, shorts as trousers, fedora as sombrero, bicycle wheel as wheel. Whole-crop similarity cannot separate these; this is the main open problem.

**Mac reference.** `make recognition-trials` could not be re-run here: it needs the SAM checkpoint configured in `models.json`, which this Mac lacks. The documented Mac results predate these changes.

**Speed and memory.** See also *On the iPhone itself* below. On this Mac (M-series, Core ML on all compute units): model compile and load 1.6–2.1 s the first time; DINOv2 features 9–10 ms per crop (p95 16 ms); recognition 0.02 / 0.12 / 0.7 ms and memory rebuild 2 / 12 / 80 ms with 100 / 1,000 / 5,000 examples; validation of 16 examples 1 ms. On the iPhone 17 Pro simulator (CPU only), after a relaunch: model load 64 ms (compiled model cached), memory reload 21 ms for 15 events, 41 MB in use. The app shows the same measurements in Loop → Speed on this iPhone.

**In the app.** `TeachingLoopUITests` (`make ios-ui-test`) drives the real app on the iPhone 17 Pro simulator, in a memory of its own (`GM_UITEST_STORE`, Debug only). It teaches 12 trial photos with the scripted teacher using the app's own buttons, checks *What I know*, and runs validation (12 views, 12 individuals, 3 kinds). It then teaches a kettle as "teapot", taps Undo, checks the teapot is gone, relaunches the app, and checks that memory and the loop survived. Only the photo picker is replaced, by a Debug-only hook (`GM_UITEST_PHOTOS`), because the system picker is out of process. Results: `build/TeachingLoop.xcresult` in `ios/`.

Defects found this way and fixed: the Simulator's Core ML GPU path returned all-zero features (the Simulator now runs the model on CPU, and any degenerate vector is refused by both perception and the learner); taps on a photo with no outlines were ignored.

## Build and run

```sh
make recognition-trials ARGS=--fetch   # once: licensed photos into build/test-images
make ios-model                          # DINOv2 → ios/App/Models/DINOv2Small.mlpackage (gitignored)
make ios-learner-test                   # parity + behaviour (GroundedKit)
make ios-trials ARGS=--dinov2           # trials as photos arrive (add --confirm, or --holdout)
make ios-suite                          # reliability suite: unfamiliar, look-alikes, conditions, confirmations, corrections, persistence, speed
make ios-ui-test                        # the app, driven end to end on the simulator
cd ios && xcodegen generate && open GroundedMemory.xcodeproj
```

Without `ios/App/Models/DINOv2Small.mlpackage` the app builds and uses the Vision feature print. Examples from different encoders never mix; switching encoders starts recognition from that encoder's examples only.

## On the iPhone itself (10 December 2026)

Debug build 0.3.0 (5) on an iPhone 16 Pro Max (iOS 27.2.1), installed and driven from the Mac with `xcrun devicectl`. XCUITest could not run on the phone: its runner needs Face ID on the device for UI automation, and nobody was there to approve it. `DeviceSelfTest` (Debug only, `ios/App/Sources/OnDevice/DeviceSelfTest.swift`) runs the same checks inside the app instead. Launch it with `GM_SELFTEST=run` and then `GM_SELFTEST=verify`, copy `Documents/selftest-*.json` back, and compare with `LearnerTrials --dinov2 --device=<selftest-run.json>`. The comparison report is `build/ios-trials/device-dinov2.md`. Debug builds carry the licensed trial photos and answer key for this; Release builds do not.

| Check on the phone | Result |
|---|---|
| Same features as the Mac (36 teacher boxes, same Core ML model) | cosine median 0.9998, minimum 0.9992 |
| Categories trial, teacher answers: outcome per photo | 36 of 36 identical to the Mac; 23 named, 0 wrong, all 6 never-taught photos asked about |
| Same, teacher confirms | 36 of 36 identical; 25 named, 0 wrong |
| Where Core ML runs DINOv2 (compute plan, all units allowed) | Neural Engine: 312 of 314 operations, 99% of estimated cost |
| Vision outlines on the trial photos | 1 outline on each, covering the teacher's box on 36 of 36 |
| Confirming the same mug view again | passed test: examples 2 → 2, confirmations 0 → 1 |
| An electric kettle, never taught, after 2 mugs, 2 staplers, 1 hammer | asked *Is this the same kind of thing as “mug”?*; did not name it |
| Correcting it to "electric kettle" | mug and kettle each list the other under *Looks like, but is not* |
| A teacher's mistake (scissors taught as "teapot"), withdrawn | "teapot" absent from *What I know* |
| Relaunch | 10 events read back; *What I know* identical |

| Speed and memory | iPhone 16 Pro Max | iPhone 17 Pro simulator (CPU) | Mac |
|---|---|---|---|
| Model load, first launch after install (includes compiling for the device) | 1.8–2.0 s | — | 1.6–2.1 s |
| Model load, later launches | 45–49 ms | 57–226 ms | — |
| Features per view (whole photo plus crop) | median 53 ms, max 67 ms | — | 9–10 ms per crop |
| Recognition (≤ 36 examples) | 0.18 ms | — | 0.02 ms at 100 |
| Live mode, one whole-frame glance | 18–29 ms | — | — |
| Vision outlines, one photo | 41–51 ms | unavailable | — |
| Memory reload (10 events) | 5–7 ms | 19–32 ms (15 events) | — |
| Memory in use after launch / after 72 trial views | 65 MB / 213 MB | 41–49 MB | — |
| Thermal state during the run | nominal | — | — |

The phone is slower per view than the Mac but far inside the Live tab's half-second rhythm, and its features match the Mac's closely enough that every recognition outcome is the same.

## On a physical iPhone (needs a person)

What `DeviceSelfTest` cannot do is take new photographs, look through the camera or tap the screen. With the Debug or Release build installed:

1. **Outlines and teaching.** Teach → Take photo of a mug on a table. Expect dashed outlines around separate objects. Tap the mug, answer *What is this?* with "a mug". Repeat with two other mugs and a stapler.
2. **Recognition and reinforcement.** Photograph the first mug again from about the same spot. Expect *Recognized* or a question naming the mug. Tap *That's right*: the note should say it counts as a passed test, not a new example. From a clearly different angle, the note should say it was added as a new example.
3. **Something new.** Photograph a kettle, teapot or jug. It should ask (*What is this?*, *Is this the same kind of thing as “mug”?* or *Is this a mug?*), not state *This is a mug*. Note what it said.
4. **Correction and undo.** If it names something wrongly, tap *That's wrong* and give the right name; *What I know* should show *Looks like, but is not*. Teach any photo a wrong name and tap *Undo*; the wrong name must not appear in *What I know*.
5. **Distance.** Photograph a taught mug from across the room. Expect a hint that the thing is small in the photo, and a question rather than a wrong name.
6. **Live.** Live tab: hold each taught object in the frame. Names should update about twice a second; nothing is remembered unless you tap *Teach this*.
7. **Restart.** Force-quit the app and reopen: *What I know* and the Loop tab should be unchanged.
8. **Optional: household set.** To recalibrate the related-kind weight on your own home, photograph about 10 kinds of related household things (cups, mugs, glasses, bowls; pens, pencils, markers), 3 individuals each, and export the log (Loop → Export teaching log). The photos stay on the phone and the Mac; none of them is published.

To repeat the UI test on the phone: unlock it, keep it awake, run `xcodebuild test … -destination 'platform=iOS,id=<udid>' -only-testing:GroundedMemoryUITests` and approve Face ID when the phone asks to enable UI automation.

## Limits

- **New-kind detection is measured, not calibrated.** On a few dozen photos per scenario it makes no confident errors; on cluttered scenes with fine-grained or overlapping labels it still does (23 of 145). The related-kind weight comes from a clothing-heavy development split.
- **More questions.** The stricter evidence names fewer familiar photos without asking when memory is sparse (23 of 30, from 29).
- **Reinforcement uses a similarity rule.** Two genuinely different objects that look as alike as two views of one (two identical mass-produced mugs) are treated as the same view when confirmed; *Another one* records them separately.
- Recognition uses place, kind of place and surroundings as context. Neighbour and relation cues, foreground-pooled features, taught tendencies, broader kinds and conflict questions from the Mac learner are not ported.
- In the Simulator, Vision's instance and saliency outlines are unavailable, so a tap selects a fixed box.
- **Physical-device checks so far use the trial photos, not the camera.** The learner, encoder, outlines, persistence and speed were measured on an iPhone 16 Pro Max. Camera capture, Live mode and tapping the real interface on the phone have not been tested; they need the steps above.
- **Far away, it mostly asks.** With the object 40 px across it names 2 of 18 held-out individuals (0 wrong); the app now suggests a closer photo when the selected thing is under 100 px.
- The exported log (`Loop → Export teaching log`) is JSON Lines of the learner's events. Importing it into the Mac learner is not implemented yet.
