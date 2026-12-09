.PHONY: setup doctor dev phone check migration-status
setup:
	SAM2_BUILD_CUDA=0 uv sync --extra models
	cd web && npm ci --no-audit --no-fund
	uv run --no-sync python scripts/models.py
doctor:
	uv run --no-sync python scripts/manage.py doctor
dev:
	uv run --no-sync python scripts/manage.py dev
phone:
	uv run --no-sync python scripts/manage.py phone
check:
	uv run --no-sync pytest -q
	cd web && npm run types
migration-status:
	python3 scripts/manage.py migration-status

.PHONY: world-smoke contracts video-trials recognition-trials photo-selection object-discovery proposal-ranking correction-transfer e2e
world-smoke:
	uv run --no-sync python scripts/world_smoke.py
contracts:
	uv run --no-sync python scripts/generate_types.py
video-trials:
	uv run --no-sync python scripts/video_trials.py $(ARGS)
recognition-trials:
	uv run --no-sync python scripts/recognition_trials.py $(ARGS)
photo-selection:
	uv run --no-sync python scripts/evaluate_photo_selection.py $(ARGS)
object-discovery:
	uv run --no-sync python scripts/evaluate_object_discovery.py $(ARGS)
proposal-ranking:
	uv run --no-sync python scripts/proposal_ranking_trials.py $(ARGS)
correction-transfer:
	uv run --no-sync python scripts/evaluate_correction_transfer.py
e2e:
	node scripts/e2e_teach.mjs

.PHONY: pipeline pipeline-smoke
pipeline:
	uv run --no-sync python -m grounded_memory.pipeline $(ARGS)
pipeline-smoke:
	uv run --no-sync python scripts/pipeline_smoke.py

.PHONY: apps-check
apps-check:
	uv run --no-sync pytest -q tests/test_pipeline.py tests/test_pipeline_workspaces.py tests/test_api.py tests/test_world_api.py
	cd web && npm run test:guidance
	cd web && npm run types

# On-device learner (iPhone). See docs/ON_DEVICE.md.
.PHONY: ios-model ios-learner-test ios-trials ios-suite ios-ui-test learner-fixture
ios-model:  # coremltools is not a project dependency: install it into build/coremltools once
	test -d build/coremltools || uv pip install --python .venv/bin/python --target build/coremltools coremltools
	PYTHONPATH=build/coremltools uv run --no-sync python scripts/convert_dinov2_coreml.py --check build/test-images/mug-1.jpg
ios-learner-test:
	swift test --package-path ios/Packages/GroundedKit
learner-fixture:
	PYTHONPATH=backend uv run --no-sync python scripts/export_learner_fixture.py
ios-trials:  # ARGS=--dinov2 for the Core ML DINOv2 encoder; default is Apple's Vision feature print
	swift run -c release --package-path ios/Tools/LearnerTrials LearnerTrials "$(CURDIR)" $(ARGS)
ios-suite:  # reliability suite with the Core ML DINOv2 encoder (needs make ios-model and the trial photos)
	swift run -c release --package-path ios/Tools/LearnerTrials LearnerTrials "$(CURDIR)" --dinov2 --suite
ios-ui-test:
	cd ios && xcodegen generate && rm -rf build/TeachingLoop.xcresult && xcodebuild test -project GroundedMemory.xcodeproj \
	  -scheme GroundedMemory -destination 'platform=iOS Simulator,name=iPhone 17 Pro' -derivedDataPath build/DerivedData-ios \
	  -resultBundlePath build/TeachingLoop.xcresult -only-testing:GroundedMemoryUITests
