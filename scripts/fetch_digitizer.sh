#!/usr/bin/env bash
# Fetch Open-ECG-Digitizer at the pinned commit, plus its LFS weights.
#
# The digitizer is vendored unchanged (ADR-002): a pristine clone at one commit in
# vendor/open_ecg_digitizer, and its two weight files in vendor/digitizer_weights,
# each verified against the sha256 recorded in the upstream LFS pointer.
# Re-running is safe: finished steps are verified and skipped.
set -euo pipefail

REPO_URL="https://github.com/Ahus-AIM/Open-ECG-Digitizer.git"
COMMIT="345f44e3f94769be6c7eef43d30ec71a887d5fca"   # v1.9.4, 2026-11-25

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$ROOT/vendor/open_ecg_digitizer"
W_DIR="$ROOT/vendor/digitizer_weights"

# name  sha256  size   (from the LFS pointer files at $COMMIT)
WEIGHTS=(
  "unet_weights_07072025.pt 17fe7071ef270102631306127262fc08c250d79d4e3aeb572ab1719dd34d320b 90464067"
  "lead_name_unet_weights_07072025.pt 840bd6bf2433ee6c22db67f57c861d9d427f29e10a32eeb334f0bcf061b175a2 23296757"
)

if [ ! -d "$SRC_DIR/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone --quiet "$REPO_URL" "$SRC_DIR"
fi
git -C "$SRC_DIR" -c advice.detachedHead=false checkout --quiet "$COMMIT"
HEAD="$(git -C "$SRC_DIR" rev-parse HEAD)"
[ "$HEAD" = "$COMMIT" ] || { echo "digitizer HEAD $HEAD != pinned $COMMIT" >&2; exit 1; }
if [ -n "$(git -C "$SRC_DIR" status --porcelain)" ]; then
  echo "vendor/open_ecg_digitizer has local modifications; the vendored digitizer must stay unchanged" >&2
  exit 1
fi
echo "digitizer source: $COMMIT (clean)"

# sha256 of a file: shasum on macOS, sha256sum on Linux (shasum needs perl, absent on minimal images)
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

mkdir -p "$W_DIR"
for entry in "${WEIGHTS[@]}"; do
  read -r name sha size <<<"$entry"
  dest="$W_DIR/$name"
  if [ -f "$dest" ] && [ "$(sha256_of "$dest")" = "$sha" ]; then
    echo "weights ok: $name"
    continue
  fi
  # The pointer in the pinned tree must name the same object we expect.
  grep -q "oid sha256:$sha" "$SRC_DIR/weights/$name" || { echo "pointer mismatch for $name" >&2; exit 1; }
  curl -fsSL -o "$dest.part" "https://media.githubusercontent.com/media/Ahus-AIM/Open-ECG-Digitizer/$COMMIT/weights/$name"
  got="$(sha256_of "$dest.part")"
  [ "$got" = "$sha" ] || { echo "sha256 mismatch for $name: $got" >&2; rm -f "$dest.part"; exit 1; }
  [ "$(wc -c <"$dest.part" | tr -d ' ')" = "$size" ] || { echo "size mismatch for $name" >&2; exit 1; }
  mv "$dest.part" "$dest"
  echo "weights fetched: $name"
done
