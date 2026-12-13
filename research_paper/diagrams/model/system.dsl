user = person "Clinician or researcher" "Holds paper ECGs and needs digital signals it can trust lead by lead"
digitizer = softwareSystem "Open-ECG-Digitizer" "Third-party paper-ECG digitizer, vendored unchanged and pinned by commit" {
    tags "External"
}
dataset = softwareSystem "ECG-Image-Database" "Scans and photos of printed ECGs with their ground-truth signals, fetched from Kaggle" {
    tags "External"
}

ecgqg = softwareSystem "ECG quality-gating platform (ecgqg)" "Turns a folder of paper-ECG images into checked digital ECGs with a per-lead accept, repair or flag decision" {

    core = container "Shared core" "Plane A: contracts, digitizer adapter, overlay renderer and lead algebra, shared by build time and run time" "Python 3.12, numpy, OpenCV" {
        contracts = component "contracts"
        digitizer-adapter = component "digitizer-adapter"
        overlay-renderer = component "overlay-renderer"
        lead-algebra = component "lead-algebra"
    }
    build = container "Build plane" "Plane B: turns dataset pages into labelled training shards" "Python, supervised worker processes" {
        dataset-indexer = component "dataset-indexer"
        split-manager = component "split-manager"
        data-engine = component "data-engine"
        label-builder = component "label-builder"
        shard-writer = component "shard-writer"
    }
    learn = container "Learning plane" "Plane C: trains the error inspector, scores, calibrates with Learn-then-Test and packages the bundle" "PyTorch, ConvNeXt-Tiny, SciPy" {
        trainer = component "trainer"
        scorer = component "scorer"
        calibrator = component "calibrator"
        bundle-packager = component "bundle-packager"
    }
    runtime = container "Runtime plane" "Plane D: ecgqg run, one image in, one checked package out" "Python CLI, PyTorch" {
        runner = component "runner"
        intake = component "intake"
        digitize-stage = component "digitize-stage"
        inspector = component "inspector"
        gate-and-repairer = component "gate-and-repairer"
        package-writer = component "package-writer"
    }
    eval = container "Evaluation plane" "Plane E: the two baselines and the test-split evaluator" "Python, LightGBM" {
        baseline-scorer = component "baseline-scorer"
        evaluator = component "evaluator"
    }

    cache = container "Digitizer cache" "Atomic per-image digitizer results and an fsync'd ledger" "Files, JSONL" {
        tags "Bucket"
    }
    labels = container "Label table" "True error, error map, gain and split of every lead region" "Parquet" {
        tags "Database"
    }
    shards = container "Training shards" "Rendered six-channel lead inputs with their labels" "tar shards" {
        tags "Bucket"
    }
    runs = container "Model runs" "Checkpoints, metrics and weights of the five members and two ablations" "PyTorch checkpoints" {
        tags "Bucket"
    }
    predictions = container "Prediction tables" "Score u, member spread and error map of every calibration and test region" "Parquet" {
        tags "Database"
    }
    bundle = container "Release bundle" "Five members, calibration.json and runtime.yaml, hashed and tied to one device class" "Directory, SHA-256 manifest" {
        tags "Bucket"
    }
    results = container "Evaluation results" "Metrics, tables and figures of the test split" "JSON, CSV" {
        tags "Bucket"
    }
    inbox = container "Input folder" "Paper-ECG images" "JPEG, PNG, TIFF" {
        tags "Bucket"
    }
    outbox = container "Output folder" "Per image: signals (CSV, WFDB), lead statuses, error bounds, overlay; plus a run report" "Filesystem" {
        tags "Bucket"
    }
}
