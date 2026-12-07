"""B2 Split manager: every record, once, to train (70 %), calib (15 %) or test (15 %),
stratified by source; then 10 % of each source's train records to val.

    ecgqg split --index index.parquet --seed 17 --out splits.json [--train-only ids.txt] [--force]

Assignment (ADR-023). Within each source, records are ordered by sha256("<seed>:<record_id>")
and cut at exact quotas: the first round(0.15 n) go to test, the next round(0.15 n) to calib,
the rest to train. Val is the first round(0.10 n_train) train records in the order of
sha256("<seed>:val:<record_id>"). The result depends only on the seed and the set of
records, not on file order. Records listed in --train-only (for instance records the
digitizer may have seen) go to train and never to val, calib or test.

Images follow their record by construction: the split file maps records, and every
downstream step looks the split up by record_id.

Re-running is a no-op when the result is identical. A different result is refused while a
split file exists, unless --force; the refusal names the downstream artifacts that recorded
the old split hash.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from ecgqg.contracts import ContractError, SplitFile, load_index, load_splits, save_splits

from .common import ServiceLog

FRACTIONS = {"test": 0.15, "calib": 0.15}      # the rest is train
VAL_OF_TRAIN = 0.10
DEFAULT_SEED = 17


def _key(seed: int, rid: str, salt: str = "") -> str:
    return hashlib.sha256(f"{seed}:{salt}{rid}".encode()).hexdigest()


def assign(record_sources: dict[str, str], seed: int = DEFAULT_SEED,
           train_only: set[str] | frozenset[str] = frozenset()) -> dict[str, str]:
    """record_id -> split. Deterministic in (seed, records)."""
    by_source: dict[str, list[str]] = defaultdict(list)
    for rid, src in record_sources.items():
        if rid not in train_only:
            by_source[src].append(rid)
    out: dict[str, str] = {}
    for src in sorted(by_source):
        rids = sorted(by_source[src], key=lambda r: _key(seed, r))
        n = len(rids)
        n_test, n_calib = round(FRACTIONS["test"] * n), round(FRACTIONS["calib"] * n)
        for i, rid in enumerate(rids):
            out[rid] = "test" if i < n_test else "calib" if i < n_test + n_calib else "train"
        train = sorted((r for r in rids if out[r] == "train"), key=lambda r: _key(seed, r, "val:"))
        for rid in train[:round(VAL_OF_TRAIN * len(train))]:
            out[rid] = "val"
    for rid in train_only:
        if rid in record_sources:
            out[rid] = "train"
    return out


def downstream_artifacts(out: Path, old_hash: str) -> list[str]:
    """Artifacts next to the split file (or below its directory) that recorded `old_hash`."""
    found = []
    root = out.parent
    for p in sorted(root.rglob("*")):
        if p.suffix in (".parquet",) and p.is_file():
            try:
                from ecgqg.contracts import read_provenance

                if read_provenance(p).split_hash == old_hash:
                    found.append(str(p))
            except (ContractError, OSError, ValueError):
                continue
        elif p.name in ("manifest.json", "ledger.jsonl") and p.is_file():
            try:
                if old_hash in p.read_text(errors="ignore"):
                    found.append(str(p))
            except OSError:
                continue
    return found


def run(index: str, out: str, seed: int = DEFAULT_SEED, train_only_file: str | None = None,
        force: bool = False) -> int:
    log = ServiceLog("split")
    rows = load_index(index)
    record_sources: dict[str, str] = {}
    for r in rows:
        if record_sources.setdefault(r.record_id, r.source) != r.source:
            raise ContractError("source", f"record {r.record_id} has images from two sources", index)
    train_only: set[str] = set()
    if train_only_file:
        train_only = {ln.strip() for ln in Path(train_only_file).read_text().splitlines()
                      if ln.strip() and not ln.startswith("#")}
    split = SplitFile.build(assign(record_sources, seed, train_only), seed)
    out_p = Path(out)
    if out_p.exists():
        old = load_splits(out_p)
        if old.hash == split.hash:
            log.info(f"{out} already holds this split (hash {split.hash[:12]}); nothing to do")
            return 0
        if not force:
            deps = downstream_artifacts(out_p, old.hash)
            log.event("refused", echo=f"REFUSED: {out} holds a different split ({old.hash[:12]} -> "
                                      f"{split.hash[:12]}). Downstream artifacts with the old hash: "
                                      f"{deps or 'none found'}. Re-run with --force to replace it.",
                      old_hash=old.hash, new_hash=split.hash, downstream=deps)
            return 3
        log.info(f"--force: replacing split {old.hash[:12]} with {split.hash[:12]}")
    save_splits(split, out_p)
    counts = Counter((record_sources[r], s) for r, s in split.records.items())
    images = Counter((r.source, split.records[r.record_id]) for r in rows)
    table = {f"{src}/{s}": {"records": counts[(src, s)], "images": images[(src, s)]}
             for src in sorted(set(record_sources.values())) for s in ("train", "val", "calib", "test")}
    log.event("done", echo=f"wrote {out} (hash {split.hash[:12]}, {len(split.records)} records): " +
              ", ".join(f"{k} {v['records']}r/{v['images']}i" for k, v in table.items()),
              hash=split.hash, seed=seed, counts=table, train_only=sorted(train_only))
    return 0
