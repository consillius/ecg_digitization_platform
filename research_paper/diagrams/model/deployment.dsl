build-env = deploymentEnvironment "Build" {
    github = deploymentNode "GitHub" "Hosted git" "GitHub" {
        repo = infrastructureNode "Git repository" "Code reaches both machines only through git, so both run the same commit" "git"
    }
    gpu = deploymentNode "RTX 5090 workstation" "Shared remote GPU machine; 24 CPU cores, 32 GB RAM, 33.6 GB GPU" "Ubuntu Linux x86_64, Python 3.12, PyTorch 2.15 (CUDA 13.2), bf16" {
        gpu-core = containerInstance ecgqg.core
        gpu-build = containerInstance ecgqg.build
        gpu-learn = containerInstance ecgqg.learn
        gpu-cache = containerInstance ecgqg.cache
        gpu-labels = containerInstance ecgqg.labels
        gpu-shards = containerInstance ecgqg.shards
        gpu-runs = containerInstance ecgqg.runs
        gpu-predictions = containerInstance ecgqg.predictions
    }
    mac = deploymentNode "MacBook Pro" "Apple silicon; 18 CPU cores, 26 GB RAM; receives the handover copy" "macOS arm64, Python 3.12, PyTorch 2.15 (MPS), CPU for calibration" {
        mac-learn = containerInstance ecgqg.learn
        mac-eval = containerInstance ecgqg.eval
        mac-labels = containerInstance ecgqg.labels
        mac-predictions = containerInstance ecgqg.predictions
        mac-bundle = containerInstance ecgqg.bundle
        mac-results = containerInstance ecgqg.results
    }
    gpu -> mac "Handover copy: runs, prediction tables, labels, calib and test shards; checksums verified" "rsync over SSH"
    github.repo -> gpu "Same commit, git clone and pull" "HTTPS"
    github.repo -> mac "Same commit" "HTTPS"
}

run-env = deploymentEnvironment "Runtime" {
    github = deploymentNode "GitHub" "Hosted git" "GitHub" {
        repo = infrastructureNode "Git repository" "One codebase; the machine is chosen by config files" "git"
    }
    mac = deploymentNode "MacBook Pro" "Apple silicon; device class mps, bundle v1-mps" "macOS arm64, PyTorch 2.15 (MPS, bf16); digitizer U-Nets on MPS, rest on CPU" {
        mac-runtime = containerInstance ecgqg.runtime
        mac-core = containerInstance ecgqg.core
        mac-bundle = containerInstance ecgqg.bundle
        mac-inbox = containerInstance ecgqg.inbox
        mac-outbox = containerInstance ecgqg.outbox
    }
    gpu = deploymentNode "RTX 5090 workstation" "Device class cuda, bundle v1-cuda" "Ubuntu Linux x86_64, PyTorch 2.15 (CUDA 13.2, bf16)" {
        gpu-runtime = containerInstance ecgqg.runtime
        gpu-core = containerInstance ecgqg.core
        gpu-bundle = containerInstance ecgqg.bundle
        gpu-inbox = containerInstance ecgqg.inbox
        gpu-outbox = containerInstance ecgqg.outbox
    }
    github.repo -> mac "Same code" "HTTPS"
    github.repo -> gpu "Same code" "HTTPS"
}
