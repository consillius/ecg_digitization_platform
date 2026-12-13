#!/usr/bin/env bash
# Validate the workspace, export every view, render SVG and vector PDF.
# Follows docs/structurizr-style.md section 5. Docker is used when available; otherwise set
# STRUCTURIZR_CLI (path to structurizr.sh of structurizr-cli 1.34.0) and PLANTUML_JAR.
set -euo pipefail
cd "$(dirname "$0")"

cli() {
    if [[ -n "${STRUCTURIZR_CLI:-}" ]]; then "$STRUCTURIZR_CLI" "$@"
    else docker run --rm -v "$PWD":/usr/local/structurizr structurizr/cli:1.34.0 "$@"; fi
}
plantuml() {
    if [[ -n "${PLANTUML_JAR:-}" ]]; then java -Djava.awt.headless=true -jar "$PLANTUML_JAR" "$@"
    else docker run --rm -v "$PWD/out":/data plantuml/plantuml "$@"; fi
}

cli validate -workspace workspace.dsl
rm -rf out && cli export -workspace workspace.dsl -format plantuml/structurizr -output out
if [[ -n "${PLANTUML_JAR:-}" ]]; then plantuml -tsvg out/*.puml; else plantuml -tsvg /data/*.puml; fi

# one folder per group of views, named by the key prefix
for svg in out/structurizr-*.svg; do
    key=$(basename "$svg" .svg); key=${key#structurizr-}
    [[ "$key" == *-key ]] && group=legends || group=${key%%-*}
    mkdir -p "model/rendered/$group"
    cp "$svg" "model/rendered/$group/$key.svg"
    rsvg-convert -f pdf "$svg" -o "model/rendered/$group/$key.pdf"
done
echo "rendered to model/rendered/"
