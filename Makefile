PY := .venv/bin/python

.PHONY: setup vendor test test-fast lint check-plane-a golden fetch-sample validate-sample fetch-all \
        build-all index split digitize-all labels shards check-plane-b variant-sheets \
        train train-ensemble bench-train check-plane-c1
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

# ---------------------------------------------------------------- plane B: build plane
# Each step skips itself when its output is up to date with its inputs (ADR-027).
DATASET ?= data/ecg-image-database
WORK    ?= data/build
DEVICE  ?= mps
WORKERS ?= 2
JOBS    ?= 8
ECGQG   := $(PY) -m ecgqg.cli

build-all: index split digitize-all labels shards     # plane B end to end (planes C+ extend it)

index:
	$(ECGQG) index --dataset $(DATASET) --out $(WORK)/index.parquet --workers $(JOBS)

split:
	$(ECGQG) split --index $(WORK)/index.parquet --seed 17 --out $(WORK)/splits.json

digitize-all:
	$(ECGQG) digitize-all --index $(WORK)/index.parquet --splits $(WORK)/splits.json --cache $(WORK)/cache \
		--workers $(WORKERS) --device $(DEVICE)

labels:
	$(ECGQG) labels --cache $(WORK)/cache --index $(WORK)/index.parquet --splits $(WORK)/splits.json \
		--out $(WORK)/labels.parquet --workers $(JOBS)

shards:
	$(ECGQG) shards --split all --labels $(WORK)/labels.parquet --splits $(WORK)/splits.json \
		--cache $(WORK)/cache --out $(WORK)/shards --workers $(JOBS)

check-plane-b:      # verify every plane B guarantee on a finished build -> $(WORK)/plane_b_report.json
	$(PY) scripts/plane_b_check.py --work $(WORK)

variant-sheets:     # contact sheets for checking configs/variants.yaml
	$(PY) scripts/variant_sheets.py --dataset $(DATASET) --out $(WORK)/variants

# ---------------------------------------------------------------- plane C: learning plane
# Results come from MODEL_CFG; speed from MACHINE_CFG (default: configs/machine/{cuda,mps,cpu}.yaml by what
# this computer has). Same code on every machine (ADR-028). A rerun resumes the run directory.
MODEL_CFG   ?= configs/model.yaml
MACHINE_CFG ?=
SEED        ?= 0
RUNS        ?= runs
SEEDS       ?= 0 1 2 3 4
MACHINE_ARG := $(if $(MACHINE_CFG),--machine $(MACHINE_CFG),)
RUN_NAME     = $(shell $(PY) -c "import yaml; print(yaml.safe_load(open('$(MODEL_CFG)'))['name'])")

train:              # one ensemble member: make train MODEL_CFG=configs/model_mac.yaml SEED=0
	$(ECGQG) train --config $(MODEL_CFG) $(MACHINE_ARG) --seed $(SEED) --out $(RUNS)/$(RUN_NAME)/seed$(SEED) \
		--shards $(WORK)/shards

train-ensemble:     # members one after another (SEEDS="0 1 2" for the Mac plan); stops at the first failure
	set -e; for s in $(SEEDS); do $(MAKE) train SEED=$$s; done

bench-train:        # Stage 0: training regions/s per precision and input size on this machine
	$(PY) scripts/c1_bench.py --machine $(if $(MACHINE_CFG),$(MACHINE_CFG),configs/machine/mps.yaml) \
		--out $(WORK)/bench_train.json

check-plane-c1:     # verify the C1 guarantees on the runs in data/plane_c_real (see results.md)
	$(PY) scripts/plane_c1_check.py --dir data/plane_c_real
