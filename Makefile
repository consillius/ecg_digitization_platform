PY := .venv/bin/python

.PHONY: setup vendor test test-fast lint check-plane-a golden fetch-sample validate-sample fetch-all
RECORDS ?= 3

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev]"
	./scripts/fetch_digitizer.sh

vendor:
	./scripts/fetch_digitizer.sh

test:
	$(PY) -m pytest -q -W ignore::DeprecationWarning

test-fast:          # everything except the tests that run the digitizer
	$(PY) -m pytest -q -W ignore::DeprecationWarning -m "not digitizer"

lint:
	$(PY) -m ruff check src tests scripts

check-plane-a:      # run the shared core end to end on 23 pages and write data/plane_a_check/report.json
	$(PY) scripts/plane_a_check.py --device $${DEVICE:-mps}

golden:             # regenerate renderer golden files after an intentional renderer change
	ECGQG_UPDATE_GOLDEN=1 $(PY) -m pytest -q tests/test_renderer.py::test_golden_files

fetch-sample:       # Kaggle access check: index, 64 KiB archive probe, whole records across D0/D1/D2 (needs .env)
	$(PY) -m ecgqg.cli fetch-dataset list
	$(PY) -m ecgqg.cli fetch-dataset probe
	$(PY) -m ecgqg.cli fetch-dataset sample --records $(RECORDS)

validate-sample:    # check downloaded files and records -> data/ecg-image-database/_fetch/validation.json
	$(PY) scripts/validate_dataset_sample.py

fetch-all:          # the whole dataset (35.5 GB archive, resumable, then extracted): run on the build machine
	$(PY) -m ecgqg.cli fetch-dataset all

# build-all: chained in plane B onwards (index, split, digitize-all, labels, shards, ...)
