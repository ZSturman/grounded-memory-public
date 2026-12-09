# Learning what things are

V1 of the learner is about **what things are, what distinguishes them, where they tend to be, and how they relate to other things**. A teacher names things; the learner keeps each observation as evidence, learns categories from them, recognizes later views with stated uncertainty, uses context to tell look-alikes apart, asks when that would help, and learns from corrections and exceptions without overwriting what it was told before. Nothing about any particular object or place is built in: every category, kind of place and association comes from teaching and experience.

Causal and temporal learning (events, expectations, interventions) remains in place from earlier work, but it is not what V1 is built around. See [WORLD_MODEL](WORLD_MODEL.md) for those and for the engine's ordering and provenance rules, and [TEACHING](TEACHING.md) for the teacher's side.

## What the learner represents

Everything lives in the existing SQLite store (`entities`, `world_*` tables). No second database was added.

| Concept | Stored as | Notes |
|---|---|---|
| **Individual** | `entities` row, kind `object` (or `place`, `sound`), with its examples | Two things that look alike are two individuals until the teacher says *the same one*. Each example keeps its observation, region features, encoder, sensor, place and measured appearance. |
| **Category** | `entities` row, kind `concept`, identified by the teacher's normalized words | The same words name the same category, with or without a plural *s* (“kitchen”, “kitchens”); “glass” and “glasses” stay apart. No taxonomy is predefined. The teacher's article is kept (“an analog clock”, but “toilet paper”) for phrasing. |
| **Membership** | belief `instance_of` individual → category | Taught (source human). Naming something creates it; a correction moves it with a revision. A contested membership no longer counts for recognition but stays in history. |
| **Broader kinds** | belief `kind_of` category → category | Taught, or confirmed from a reading of the teacher's words. Never inferred from model knowledge. |
| **Two names, one kind** | belief `same_as` between categories | Recognition pools them; retracting the belief separates them again. |
| **Look alike / are different** | `similar_to` (measured) and `distinct_from` (taught) | Created by a correction: the learner proposed X, the teacher said Y. Similarity is not membership. |
| **Measured features** | `appearance` on each example | Colour (mean Lab, share, an approximate colour word from fixed HSV bins), shape (elongation, solidity, circularity, fill, holes), size in the frame, texture. Numbers first; the words describe numbers, not things. |
| **Described features** | belief `has_feature`, scoped to an individual or a category | Only from a confirmed reading of the teacher's words, with polarity (“has a handle”, “doesn't”). |
| **Places and kinds of place** | place entities, `instance_of` a place category, `part_of` a larger place | A place named “kitchen” belongs to the category *kitchen*; “Grandma's kitchen, a kitchen” is an individual place of that kind. `part_of` nests places as deeply as the teacher describes (building → room → corner). |
| **Sighting** | `world_sightings` row | Immutable evidence: one teacher-confirmed observation of a category, with its place, surroundings (scene features), the other things in view and their image-plane relations, the reply, what the learner had thought before, and whether it was an exception. A *counter-sighting* records what a view was **not**. |
| **Contextual tendency** | belief `typically_in` category → place or kind of place | Observed ones are supported by sightings and are `tentative` until seen in two separate experiences; strength is always shown as counts (“bathroom: 4 of 4”). Taught ones (“more common in workshops”) keep the teacher's strength and statement, optionally scoped to one individual's look. Retracting either removes it from recognition. |
| **Taught relation** | belief `related` with a relation word | From relation questions or confirmed readings (“part of the machine”). Image-plane relations stay measurements in sightings. |
| **Reading** | `world_interpretations` row | A proposed structured reading of the teacher's words, with exact quotes, waiting for confirmation. Changes nothing until confirmed. |

Every belief keeps its source (human, observation), supporting and conflicting evidence, certainty, version and revision history. Teachings are never edited. A correction, contradiction or resolution appends; nothing earlier is deleted.

### What generalizes, and how far

Properties are reported with how much evidence stands behind them:

- **one individual** — seen on one individual only (“white (only one seen)”);
- **so far** — the same on every individual, but fewer than three;
- **common** — shared by at least 80% of three or more individuals;
- **varies** — individuals differ.

A tendency is a count, never a rule, and one sighting makes it `tentative`. A universal claim exists only as a teacher's statement, and is still fallible. Uncertain hypotheses are proposals (readings) or recognitions, neither of which is stored as knowledge.

## Recognition

`world/recognition.py` interprets a region with what has been learned and never writes memory. It reads a cached snapshot of the categories, examples, sightings and context counts, rebuilt only when knowledge changes.

With `GM_OBJECT_FEATURES=foreground`, the perception worker pools the DINO patch features that fall inside an object's outline in the same forward pass as the existing crop embedding. A category can use the pooled cue when its compatible confirmed examples all have it. The two appearance scores share weight, and an unaided decision requires agreement from the crop-only category policy. Individual matching and teacher vetoes still use the crop embedding. Historical examples continue to match, and the added field requires no database migration. [Evaluation](LEARNING_ITERATION.md)

For each learned category it combines evidence as log-likelihood ratios against “something else”:

1. **Appearance.** The similarity of the region to the category's nearest taught example is scored as the best of *n* comparisons (*n* = the category's individuals) under both hypotheses, so a category taught more often is not favoured for that reason. The pairwise similarity distributions — another view of the same individual, another individual of the same kind, a different kind — start from defaults measured on real DINOv2 views and are then re-estimated from the learner's own examples, weighted by the number of examples rather than pairs. “0.6 similar” therefore means what this learner's experience says it means.
2. **Counterexamples.** A view the teacher said was *not* this category lowers it, but only when that view looks like the very same thing or when what it really was isn't another candidate; otherwise the other category's own examples already carry that evidence and counting it again would double-count.
3. **Context.** Where it was seen and what was around it, from counted, teacher-confirmed sightings with additive smoothing:
   - *where*: the place, each kind of place it belongs to (including those of larger places it is part of), how the surroundings look (soft match of whole-scene features, used only when the thing fills less than 35% of the view), and taught tendencies. These describe one thing, so only the most telling counts;
   - *around*: confidently recognized things in the same view and their image-plane relations can query the learned associations. Training counts for these associations require both regions to have teacher-confirmed labels in that view. Overlapping outlines are treated as parts or alternative outlines of the same thing, not as neighbours, unless one encloses the other and is at least four times larger.

   Each cue is capped at a factor of 3 and the total at 6, so context can tip a close call but never overrides a clear appearance. A place or kind of place where nothing was ever confirmed is no evidence either way, and surroundings that resemble none seen before say nothing.

“Something new” competes with every category. The prior over learned categories is uniform; the novelty prior shrinks as more individuals are taught (3 / (individuals + 3), at least 0.15).

The posterior gives one of five decisions:

| Decision | When | What happens |
|---|---|---|
| `known` | top ≥ 0.9, ahead by ≥ 0.5, similarity at least typical for the kind, and context not against it | Recognized; no question |
| `tentative` | top known category, not confident enough — or confident, but context argues against it or the kind was never confirmed in this kind of place | “Is this X?” (or “Is this the X I've seen before?” when it looks like the same individual) |
| `ambiguous` | two learned categories both ≥ 0.2 and within 0.35, or appearance and context point to different ones | “Is this X or Y?” |
| `similar` | something new is likelier, but one category is at least 0.15 | “Are these the same kind of thing?”, with the remembered example |
| `novel` | nothing learned fits | “What is this?” |

The first-time-in-this-context rule is what makes the learner say “Is that paper towels? … I haven't seen paper towels in a bathroom before, so I'm checking” instead of assuming. After one confirmation that context is familiar, so it costs at most one question per category and kind of place. A view that looks like the very same individual is still recognized anywhere.

These are engineering thresholds on a posterior built from uncalibrated similarities; the probabilities are how the evidence balances, not calibrated certainty, and the interface says so.

### Suggesting a kind of place

When a view has no established location or strong candidate for a particular place, `world/scenes.py` can propose a kind in the usual place question. It builds profiles from co-visible, individually confirmed objects in views whose place was explicitly confirmed. A cue needs two distinct categories, independent source recordings and at least two distinct places of the same kind. A repeated image-plane relation can increase the pair's weight. Each kind gets its strongest pair only, with weight reserved for an unfamiliar kind. A single object, overlapping regions, or a tie cannot settle a kind.

At inference, regions must each qualify as `known` on the recognizer's appearance and counterexamples alone. The lookup has no scene, place or neighbour context. The resulting suggestion and its reason live on the question, with location still unset. A positive answer teaches a new place of the proposed kind. A negative answer reopens the ordinary naming form. Neither a model's guess nor a legacy location match counts as a training label for this profile. The score is a heuristic, and the current profile learns from objects confirmed in the same frame as the place answer.

### Explanations come from the computation

`explain` writes one sentence per term that was actually used: the nearest example and how closely it resembles it, the deciding context cue with its counts, a counterexample, the appearance/context conflict, or the reason it is checking. The disclosure *Why do I think so?* shows that sentence; *How I weighed it* shows every candidate's probability bar, similarity and the cues that supported or counted against it. Tests check that context sentences name only cues that were used.

## Asking

`learning.thing_question` turns a recognition into at most one question per region, and the engine adds two kinds of its own:

| Question | Kind / mode | Asked when |
|---|---|---|
| What is this? | `identify` / `name` | Nothing learned fits |
| Is this X? / Is this the X I've seen before? | `identify` / `confirm`, `identity` | One category is likely but not certain, or the context is new for it |
| Is this X or Y? | `identify` / `choose` | Two categories fit, or appearance and context disagree |
| Are these the same kind of thing? | `compare` / `same_kind` | It partly resembles a category; both pictures are shown |
| Earlier you taught me … as X; now you said Y. Which is right? | `clarify` / `conflict` | Two answers about the same individual or two near-identical views disagree |
| Is X usually found in Z? | `context` / `typicality` | A recognized kind of thing is in a kind of place where it was never seen while other things were |
| How is X related to Y? | `relation` | Two recognized things are measured inside, above or below one another and nobody has related them |

What keeps questions few:

- Recognized things are not asked about, and known things in familiar places are never re-asked.
- Every question about a thing counts against the teacher's per-scene budget (`max_object_questions_per_scene`), and something must be seen twice before it is asked about (a photo is one look).
- A question about something that looks like a thing already asked about in this place — answered, saved for later or dismissed — is not asked again.
- Comparisons, conflicts, context and relation questions are asked once per pair for the whole learner.
- When the place of a view becomes known, its unshown questions are read again with the place; when the teacher answers, the other unshown questions about that recording are read again with what was just learned, and dropped if the thing is now recognized.
- *Not sure*, *Ask me later* and *Not important* teach nothing.

Priority grows with the uncertainty that an answer would resolve (choosing between known kinds and resolving conflicts rank above naming one more new thing).

## Teaching and correcting

| Reply | Effect |
|---|---|
| A name | New individual (or the same one, if the teacher says so) with this example; `instance_of` the named category; a sighting with its context; observed `typically_in` support |
| Yes | The proposed category; a new individual unless *the very same one* is chosen |
| Another X | A new individual of X; a different name for it becomes a kind of X |
| No, it's Y | Y as above, **and** a counter-sighting for X, `distinct_from` X (taught) and `similar_to` X (measured). X's own examples are untouched |
| No to a category (no name) | A category counter-sighting, then “What is it, then?” |
| No to the same individual (no name) | An identity counter-sighting, then “What is it, then?” The category remains available for recognition. |
| Choosing one of two | That category; a counter-sighting for the other |
| Same kind / different kinds | Joins the category as another appearance, or keeps them apart and asks for the name |
| A conflict resolution | The side found wrong is withdrawn from recognition and becomes evidence against itself; memberships are contested with their history. Or both stand, as kinds of one another, two names for one thing, or different things that look alike |
| Usually / sometimes / rarely | A taught tendency, used by recognition |
| A relation | A taught `related` belief |

A sighting made where the learner did not expect the category is marked as an **exception**: it widens the tendency rather than being overruled by it (Stage C of the brief).

When a category fits but several taught individuals also fit, recognition can suggest the category and leave the identity open. A single appearance match is still an identity candidate until the teacher confirms it. Near-matching rejected views can veto an identity candidate. Older bare identity rejections use the original question to recover their scope when read. [Independent results and calibration limits](RECOGNITION_RELIABILITY.md)

### Explanations in the teacher's own words

Anything beyond the direct answer becomes a **reading**: proposed facts, each with the exact words it came from — a shared category, a kind of, different kinds, has / doesn't have, usually found in, part of / attached to. References are resolved against the things in question: *this / these* point at what is in view, *that / the other* away from it, and descriptions are matched against each individual's name and **measured** appearance (“the white roll” is the earlier one that measured white). Measurement can name a colour differently from the teacher, so every matched phrase is shown with what it was matched to — *this one*, or *the earlier gray and white one (paper towels, in public restroom)* — and the teacher can point it at another before saving. An unresolved reference is not guessed; the teacher is asked which one. Readings teach nothing until the teacher checks them; confirmed facts become beliefs sourced to the teacher, with the reading as provenance; unchecked ones stay proposals.

Two extractors share one validation step (`interpretation.validate`: every field must quote the teacher, and each fact must say what its kind needs):

- `rules-v1` (always available): a small set of generic English constructions. It names nothing in advance and misses anything phrased differently.
- A local language model through LM Studio on loopback (`POST /api/v2/teachings/{id}/interpret`), as another proposal. Tested with `google/gemma-4-12b-qat`: it agreed with the rules on the brief's paper-towel sentence and found a relation the rules missed, but also proposed “doesn't” and “Sometimes” as features; the shape check removes those, and confirmation remains the safeguard. Any OpenAI-compatible local server works; none is required.

## Persistence

Categories, individuals, examples, sightings, beliefs, readings and teachings are rows in the existing store, so everything survives restarts (Test G restarts the engine and the API). The recognition snapshot is rebuilt from them; nothing learned lives only in memory. Tables added in place for existing learners: `world_sightings`, `world_interpretations` (plus an index on belief predicates). Observation integrity digests cover only sensed evidence, not memory-derived matches, so a frame sent again after teaching is a retry, not a conflict.

## Perception

| Component | License | Use here | Counts as |
|---|---|---|---|
| DINOv2-small (in use) | Apache 2.0 | Region and whole-scene features; recognition, surroundings, scene cuts | Measurement |
| SAM 2.1 tiny (in use) | Apache 2.0 | Outlines from proposals, a teacher's point or box, outline correction | Measurement |
| OpenCV appearance (new) | Apache 2.0 | Colour, shape, size, texture of each outline | Measurement |
| Image-plane relations (new) | — | inside / above / below / beside / near between outlines of one picture; metric relations from ARKit depth when present | Measurement, marked `image` or `metric` |

Recognition needs no retraining when something new is taught: it is example memory with nearest-neighbour retrieval over a NumPy matrix per encoder, a likelihood calibrated on the learner's own examples, and counted context. Measured on this Mac with 384-dimensional features: one recognition took 0.16 ms against 30 taught examples (10 categories), 0.7 ms against 300 (50) and 4 ms against 2,000 (200); rebuilding the snapshot after a teaching took 3, 50 and 162 ms. Perception dominates: about 0.7 s per photo for DINOv2 features and SAM outlines after a one-time 4 s model load. The per-category loop is plain Python; a vectorized or indexed version is the first optimization if memories grow into the tens of thousands of examples.

Uploaded photos encode the frame once in SAM and prompt a 7 × 7 grid, points inside edge groups, and up to three contour boxes. The pipeline ranks masks and suppresses repeats by mask overlap. An optional local YOLOX-Nano checkpoint can provide ranked box prompts. Proposal geometry and teacher-confirmed recognition remain separate. Live and video capture use the faster contour path. The photo path falls back to contours if SAM is unavailable or offers no eligible masks. Crop identity includes the alpha mask so different outlines on the same rectangle retain distinct assets. See [automatic object discovery](OBJECT_DISCOVERY.md) for the independent mask evaluation and performance.

Recommended, not integrated: OpenCLIP/SigLIP (MIT / Apache 2.0) for a second embedding that might separate look-alikes, and Depth Anything V2 Small (Apache 2.0; larger variants are CC BY-NC 4.0) for relative depth in uploaded photos so “on” can be told from “above”. Neither was added because the current failure cases (below) are mostly about outlines and context, and adding a model needs a measured improvement first.

## Inspecting what was learned

*What I know* (`/teach`, from the second stage) shows a card per category: examples and individuals, measured looks with their scope, where it has been seen (counts) and what the teacher said about where it is found, related categories (“looks like, but is not …”), exceptions, open conflicts and every correction with the teacher's words. Places show their kinds and the places they are part of. `GET /api/v2/knowledge` returns the same as `categories`, `places` and pending `interpretations`; `GET /api/v2/questions/{id}/recognition` returns what the learner computed when it asked and how it reads that view now.

## Validation

Four kinds of evidence, reported separately. Only the last two involve real images, and only the last runs the whole application.

### 1. Synthetic behavioural tests — `tests/test_learning.py`

65 test cases (21 tests, most run over four generated worlds). Every world is drawn from a seed: invented names, kinds of thing (one pair of look-alikes, one kind with two different looks), kinds of place with several places each (`tests/worlds.py`). Feature vectors have the pairwise similarity structure measured for DINOv2 (same individual about 0.9, same kind about 0.3, different kinds about 0), so the default calibration is exercised as on real views. They are not images: passing them shows that the learning logic behaves as intended, not that visual recognition works. A scripted teacher answers from each world's ground truth.

| Test | What is checked |
|---|---|
| A — initial learning | “What is this?” for something unfamiliar; individual, membership, sighting with place, teacher's words, a `tentative` tendency; colour scoped to one individual |
| B — contextual ambiguity | A look-alike in another kind of place is proposed (not assumed), with “I haven't seen … before, so I'm checking”; asking records nothing |
| C — correction | The correction adds a counterexample and “looks like, but is not”; earlier examples are untouched; afterwards a view equally like both is read by where it is |
| D — exceptions | Teaching the first kind where the look-alike lives is kept as an exception; the probability of that kind there rises; no place ever rules it out |
| E — generalization | Two different-looking individuals share one category; their colours stay different (“varies”); a new one like the second is offered as that category |
| F — new environments | A familiar kind in a never-seen kind of place is still offered first and checked once; the new kind of place becomes a learned context |
| G — persistence | After a restart: identical recognitions (to 9 decimals), categories, corrections, and the correction still applies |
| H — question efficiency | 20 live views of three familiar things in their place raise no question; a skipped question teaches nothing and is not asked again there; a second outline of something just taught is dropped |
| I — contradictions | Two answers about one individual disagree: both kept, the learner is unsure (no `known`), asks which is right; resolving withdraws only the clashing sighting and contests the membership with history |
| J — generality | On three further seeds: held-out individuals of taught kinds offered correctly ≥ 60%, at most one confident wrong answer, never-taught kinds asked about; five taught individuals against one do not decide between look-alikes |

Also covered: explanations name only cues that were used; a reading teaches nothing until confirmed, and “the <colour> one” / “these … ones” resolve by measured colour and by *these*; a model's readings are kept only where they quote the teacher and say something; properties become “common” only across three individuals; places nest and their kinds are context; plural-tolerant category names; a frame sent again after teaching is a retry.

### 2. Real perception — `make recognition-trials` (photos via `ARGS=--fetch`)

The application's perception code on 59 freely licensed Wikimedia Commons photos (authors, licenses and checksums in [TEST_IMAGES.json](TEST_IMAGES.json)): DINOv2-small and SAM 2.1-tiny, the outline prompted by the teacher's pointing box. Each photo is assessed after its place is answered and **before** anything about the thing is taught; then the scripted teacher answers. Reports: `build/recognition-trials/rolls.md`, `build/recognition-trials/categories.md` (JSON beside them).

**Look-alikes in context (development set).** 23 photos of paper towels and toilet paper in kitchens, bathrooms, public restrooms, an office, a lab and a patio. This set was used during development: it exposed the misleading “surroundings” sentence fixed above, and the surroundings threshold (0.65) was set from its scene similarities. Read it as a demonstration, not a held-out result.

| Outcome (21 photos once both kinds were known, plus 2 first photos) | With context | Context cues disabled |
|---|---|---|
| Named correctly without asking | 6 | 6 |
| Asked, offering the right kind first | 11 | 5 |
| Asked, offering the right kind second | 4 | 9 |
| Did not recognize (asked what it is) | 0 | 1 |
| **Named wrongly without asking** | **0** | **0** |
| First guess right | **17 of 21** | 11 of 21 |
| Questions about things | 17 | 17 |

The first toilet-paper photo produced the brief's Stage B, unprompted (verbatim from the report):

> Is this paper towels? I think this may be paper towels. It resembles the paper towels you showed me in kitchen. I haven't seen paper towels in bathroom before, so I'm checking.

and later, for paper towels in a public restroom:

> I'm not sure whether this is paper towels or “toilet paper”. It closely resembles 4 of the paper towels you've shown me. I've seen paper towels in a public restroom before. Its appearance is closer to “toilet paper”, but where it is suggests paper towels.

(“toilet paper” is quoted because the scripted teacher never used the name in a sentence; see the article limitation below.) The four misses, each still asked with the right kind second: the first paper towels in a public restroom and the paper towels in an office were first guessed as toilet paper, and both toilet-paper rolls in public restrooms as paper towels — kinds of place with no or few confirmed sightings at that point.

**Unrelated kinds (held out).** 36 product-style photos: staplers, mugs and claw hammers taught as they come (8 each, interleaved), then scissors, electric kettles and padlocks never taught before they appear. Not used during development; first run before the final explanation and neighbour fixes (which do not affect single-outline photos), and the final re-run gave identical outcomes.

| Outcome | Photos |
|---|---|
| Later photos of taught kinds named correctly without asking | 20 of 21 |
| Later photo of a taught kind not recognized (asked) | 1 |
| Never-taught kind at first sight: asked (twice with a wrong guess to confirm, once “What is this?”) | 3 of 3 |
| After one teaching, later photos of those kinds named correctly | 8 of 9 (1 asked, right kind second) |
| **Named wrongly without asking** | **0** |
| Questions about things | 8 for 36 photos |

These kinds look clearly different, which is the easy case; the look-alike set is the hard one.

### 3. Human-guided integration over HTTP — `tests/test_learning_api.py`

Through the paired API and the native sample path, with perception replaced by fixed regions (as in `tests/test_api.py`): teach a thing and a kind of place; a look-alike elsewhere is proposed with its reason and the “why” endpoint agrees; the correction appears on both cards; an explanation becomes a reading, confirming one fact teaches only that fact, and a retried review is not applied twice; after an API restart the categories, corrections and readings are intact and a view equally like both look-alikes, in a bathroom, is offered as the one taught there. A second test merges two category names and separates them again by retracting the merge.

### 4. The application, end to end — `make e2e`

Headless Chrome drives the production build of `/teach` against a disposable backend with real perception (automatic outline proposals, SAM, DINOv2) — the Claude in Chrome extension was not connected, so the script uses the DevTools protocol, including the page's own file input. Eight photos, 31 questions answered from the answer key with the cards' own buttons and fields (10 of the 21 questions about things were “Not important”, because the outline was of another part of the picture), one reading reviewed, and the backend restarted mid-run. All 14 checks pass: an empty learner; an unfamiliar thing asked about and taught; a look-alike elsewhere proposed with its reason and corrected; the taught kind offered first in another bathroom; paper towels in a public restroom taught as an exception; a different-looking member taught with an explanation that came back as a reading to confirm; the reading showing which roll each phrase was matched to, and keeping the teacher's choice (the learner had matched “the white roll” to the restroom roll that measured gray and white, because the kitchen rolls measured orange and brown under warm light; the teacher pointed it at a kitchen roll); both categories inspected with places, corrections and exceptions; all of it unchanged after the restart; afterwards toilet paper in a bathroom proposed as toilet paper and paper towels in a public restroom as paper towels; the knowledge view fits a 390 px phone width.

The first version of one check required a single “Is this toilet paper?” in the second bathroom; the learner asked “Is this toilet paper or paper towels?” (right kind first), which is reasonable with one example of a look-alike, so the check now tests that the taught kind is offered first. Runs also surfaced, and led to fixes for: a question repeated for a second outline of the same roll, “these brown ones” resolved to the wrong towel, a reading that did not say which earlier roll a phrase was matched to, a “Why” panel left open from the previous question, the explanation's ungrammatical plurals, and spurious “near paper towels” context from fragments of one roll.

Screenshots and the transcript: `build/e2e/` (`transcript.json`). Three are in the docs:

![The learner unsure between toilet paper and paper towels, with its reasons](images/recognition-why.jpg)

![A reading of the teacher's explanation, each fact with its quote and the thing it was matched to](images/explanation-reading.jpg)

![What I know: categories with where they were seen, looks, corrections and exceptions](images/category-knowledge.jpg)

### Regression on recordings — `make video-trials`

The earlier video trials still pass with the new learner: the lab video (4 of 4 checks) and five clock videos (11 of 11: each watched to the end, place asked first in every scene, analog and digital clocks learned as kinds of clock, their difference kept). They ask a little more than before — 19 questions instead of 17 for the lab video, 32 instead of 29 for the clocks — mostly because the learner now proposes what it has learned (“Is this … ?”, “Are these the same kind of thing?”: 12 of the lab video's 19 questions are about things, 10 of them proposals) instead of asking “What is this?” again. That run also showed the article problem below: the scripted teacher's corrections read “No, it's laser module”, so the learner asked “Is this laser module?”; the interface and scripted teachers now reply “No — …”, so only the teacher's own words decide the article. Reports: `build/video-trials/`. Running them also exposed the evidence-digest bug described above.

### Photo selection follow-up

On the eight V1 browser photos, three legacy contour boxes reached 0.5 box IoU with the intended target in at least one proposal, compared with seven using the grid. In the kitchen-window photo, the old proposals selected a bag and items on the counter. The grid gave the roll itself a box IoU of 0.87. On the covered-roll photo the grid's best box reached 0.498, still short of the threshold. These photos were used to inspect the failure modes and pick the implementation.

| Real browser scenario on those eight photos | V1 reproduced | Grid only | Grid and revised teaching flow |
|---|---:|---:|---:|
| Off-target visual identification or comparison questions | 10 / 21 | 12 / 22 | 3 / 11 |
| Scenario checks, including restart | 14 / 14 | 14 / 14 | 14 / 14 |

The browser answer key checks the question-box center against the target box, with direct pointing tracked separately. Improved proposal coverage alone still produced extra questions about visible distractors. After the teacher confirms a target in a photo, unshown automatic object questions from that photo now close. The teacher can point to more objects in the same photo. An extra browser case used **Correct the selection** on the office photo. The first selection was away from the roll, and a click changed the crop and version and allowed the teacher to name the roll. Both extra checks passed. Baseline, grid and final transcripts are in `build/e2e-baseline`, `build/e2e-grid` and `build/e2e-photo-selection`.

**Independent selection and frozen recognition.** `make photo-selection ARGS=--fetch` uses [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) validation boxes and the frozen [manifest](OPEN_IMAGES_EVAL.json). It has 12 teacher-guided seed photos, three separately staged kettle examples and 20 evaluation photos. Guitar/violin and spoon/fork are visually related classes. Selection used the published boxes and metadata, ordered by SHA-256 of `gm-oi-v1:` plus image ID. It required one image per photographer, zero rotation, and a box covering 2–60% of the frame that was unoccluded, untruncated and neither a depiction nor a group. Evaluation photos were never shown to the learner as examples or used to tune proposal thresholds. This split establishes independence from project training and tuning. Exposure during foundation-model pretraining is unknown.

| Metric on the 20 evaluation photos | Contours | SAM grid | Teacher-guided SAM |
|---|---:|---:|---:|
| First proposal with box IoU ≥ 0.5 | 0 | 7 | 17 |
| Any of the first three at IoU ≥ 0.5 | 0 | 8 | 17 |
| Correct confident initial name on a matched object | 0 | 2 | 7 |
| Wrong confident initial name on a matched object | 0 | 0 | 0 |
| Unseen kettles selected and queried | 0 / 4 | 3 / 4 | 4 / 4 |
| Median automatic analysis time per photo across two runs on this Mac | 0.67–0.85 s | 1.02–1.34 s | — |

Recognition is evaluated on the best matching proposal for each technique. A selection miss has no class result, including all 20 baseline contour misses. With teacher guidance, 10 of 16 familiar targets were offered correctly first, seven confidently and three with a question. The learner asked about six selected familiar targets and missed the intended object on three. For the four held-out kettles, it asked for a name on every guided example initially, offered kettle first on all four after one separate teaching, and named all four confidently after three separate teachings. On the original four categories, the count confidently named with guided outlines went from 7/16 to 8/16 to 10/16 as the kettle examples were added. After restart all frozen predictions matched. Places are unlabelled in this split. The separate V1 rolls run checks changes in context and reproduced 17/21 first guesses with context and 11/21 without, with no confident wrong names. Additional image-level outcomes are in `build/photo-selection/report.json`.

## Limits and next steps

- The revised SAM shortlist still missed 10 of 20 intended objects in the independent target sample, and first-three instance recall across the cluttered mask holdouts stayed at 28/278. Use **Correct the selection** on an active card or **Point at something in this picture** to teach a different object. The next comparison should train and test ranking on source-disjoint teacher-confirmed retargets and evaluate the optional detector outside its training domain. [Object discovery results](OBJECT_DISCOVERY.md#results)
- **Image-plane relations cannot tell “on” from “above”**, or a whole more than four times larger than a part from a container around it. Depth from ARKit is used when present; relative depth for uploaded photos is not integrated.
- **Thresholds are engineering choices**, set from small measurements (whole-photo similarity statistics, 23 scene photos). The learner re-estimates appearance similarity from its own examples, but the decision thresholds and context caps are fixed. A larger, independently labelled real set is needed to calibrate how often to ask.
- **Recognized things are not added as examples.** A category grows only from what the teacher confirmed, so recognition never reinforces itself; the cost is that repeated sightings of a familiar thing in a new look do not widen its examples unless the teacher confirms one.
- **Articles and plurals come from the teacher's usage.** “a hole punch” is countable and “it's toilet paper” is not. With no evidence the learner does not guess: it quotes the name as given (“Is this “toilet paper”?”), which is always grammatical but reads stiffly until the teacher has used the name in a sentence. A plural-looking name (“paper towels”) is used bare.
- **Explanation reading is narrow.** The rule reader handles a few English constructions; the local model reader handles more but proposes nonsense that the teacher must reject. Neither is used without confirmation.
- Scene-kind proposals have focused API tests using synthetic regions. Real multi-object scene evaluation, cross-frame co-presence, and native iPhone controls for newer question kinds and readings remain open. Category splitting is done one membership at a time.
