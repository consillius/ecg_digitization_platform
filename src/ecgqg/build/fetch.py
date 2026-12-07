"""Dataset fetcher: download ECG-Image-Database from Kaggle into data/ (ADR-017).

Runs before B1 (the indexer reads `--dataset <dir>`). Three modes:

* list:    page through the file index (metadata only) and store it.
* sample:  download every file of a few records (ground truth + all image variants),
           chosen across the top-level folders, for validation runs.
* all:     download the whole dataset, resumably. Default: the single dataset archive with
           HTTP Range resume, then extraction. Alternative: per-file downloads.

Credentials come from the environment or the repository's .env file and are never logged:
KAGGLE_API_TOKEN or KAGGLE_KEY holding a "KGAT_" access token (sent as a Bearer token),
or KAGGLE_USERNAME + KAGGLE_KEY (legacy key, HTTP basic auth).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

API = "https://www.kaggle.com/api/v1/"
DATASET = "physionet/ecg-image-database"
USER_AGENT = "ecgqg-fetch/0.1"
ROOT = Path(__file__).resolve().parents[3]
MAX_TRIES = 8


class FetchError(RuntimeError):
    pass


# ------------------------------------------------------------------ credentials
def _read_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    return out


def auth_header(env: dict[str, str] | None = None, dotenv: Path | None = None) -> str:
    """The Authorization header value. Raises FetchError (without the secret) if none is set."""
    vals = {**_read_dotenv(dotenv or ROOT / ".env"), **(env if env is not None else dict(os.environ))}
    token = vals.get("KAGGLE_API_TOKEN") or vals.get("KAGGLE_KEY")
    if token and token.startswith("KGAT_"):
        return "Bearer " + token
    if vals.get("KAGGLE_USERNAME") and vals.get("KAGGLE_KEY"):
        pair = f"{vals['KAGGLE_USERNAME']}:{vals['KAGGLE_KEY']}".encode()
        return "Basic " + base64.b64encode(pair).decode()
    raise FetchError("no Kaggle credentials: set KAGGLE_API_TOKEN (KGAT_...) or KAGGLE_USERNAME + KAGGLE_KEY "
                     "in the environment or .env")


# ------------------------------------------------------------------ HTTP
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        return None


_opener_noredirect = urllib.request.build_opener(_NoRedirect)


@dataclass
class KaggleClient:
    auth: str
    dataset: str = DATASET
    sleep: Any = time.sleep           # injectable for tests
    log: Any = print

    @classmethod
    def from_env(cls, **kw: Any) -> KaggleClient:
        return cls(auth_header(), **kw)

    # one request with retries on 429 / 5xx / network errors, honouring Retry-After
    def _open(self, url: str, headers: dict[str, str], follow: bool = True):  # type: ignore[no-untyped-def]
        delay = 2.0
        for attempt in range(1, MAX_TRIES + 1):
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
            try:
                if follow:
                    return urllib.request.urlopen(req, timeout=120)
                return _opener_noredirect.open(req, timeout=120)
            except urllib.error.HTTPError as e:
                if not follow and e.code in (301, 302, 303, 307, 308):
                    return e                                   # caller reads Location
                if e.code in (429, 500, 502, 503, 504) and attempt < MAX_TRIES:
                    wait = float(e.headers.get("Retry-After") or delay)
                    self.log(f"  HTTP {e.code}; retry {attempt}/{MAX_TRIES - 1} in {wait:.0f} s")
                    self.sleep(wait)
                    delay = min(delay * 2, 120)
                    continue
                body = e.read()[:200].decode(errors="replace")
                raise FetchError(f"HTTP {e.code} for {url.split('?')[0]}: {body}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < MAX_TRIES:
                    self.log(f"  network error {e}; retry {attempt}/{MAX_TRIES - 1} in {delay:.0f} s")
                    self.sleep(delay)
                    delay = min(delay * 2, 120)
                    continue
                raise FetchError(f"network error for {url.split('?')[0]}: {e}") from None
        raise FetchError("unreachable")

    def api_json(self, path: str) -> dict[str, Any]:
        with self._open(API + path, {"Authorization": self.auth}) as r:
            return json.loads(r.read())

    # -- metadata ------------------------------------------------------------
    def view(self) -> dict[str, Any]:
        return self.api_json(f"datasets/view/{self.dataset}")

    def list_files(self, page_size: int = 1000) -> list[tuple[str, int]]:
        files: list[tuple[str, int]] = []
        token = None
        while True:
            q = f"pageSize={page_size}" + (f"&pageToken={urllib.parse.quote(token)}" if token else "")
            page = self.api_json(f"datasets/list/{self.dataset}?{q}")
            if page.get("hasErrorMessage"):
                raise FetchError(f"listing failed: {page.get('errorMessage')}")
            files += [(f["name"], int(f["totalBytes"])) for f in page.get("datasetFiles", [])]
            token = page.get("nextPageToken")
            if not token:
                return files

    # -- downloads -------------------------------------------------------------
    def signed_url(self, name: str | None = None) -> str:
        """Kaggle answers a download request with a redirect to a signed storage URL.
        The redirect is followed without the Authorization header, so the token never
        leaves kaggle.com."""
        path = f"datasets/download/{self.dataset}" + (f"/{urllib.parse.quote(name, safe='')}" if name else "")
        resp = self._open(API + path, {"Authorization": self.auth}, follow=False)
        loc = resp.headers.get("Location")
        if not loc:
            raise FetchError(f"no redirect for {name or 'archive'} (HTTP {getattr(resp, 'status', resp.code)})")
        return loc

    def download(self, name: str | None, dest: Path, expected_size: int | None = None,
                 max_bytes: int | None = None) -> dict[str, Any]:
        """Stream one file (or the archive, name=None) to dest, resuming a .part file.
        With max_bytes, only that many bytes are fetched (a probe), and nothing is renamed."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        if max_bytes is None and dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
            return {"name": name, "status": "exists", "bytes": dest.stat().st_size}
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() and max_bytes is None else 0
        url = self.signed_url(name)
        headers = {}
        if max_bytes is not None:
            headers["Range"] = f"bytes=0-{max_bytes - 1}"
        elif have:
            headers["Range"] = f"bytes={have}-"
        with self._open(url, headers) as r:
            status = r.status
            total = r.headers.get("Content-Range", "").rsplit("/", 1)[-1] if status == 206 else r.headers.get(
                "Content-Length")
            mode = "ab" if (have and status == 206) else "wb"
            got = 0
            h = hashlib.sha256()
            with open(part, mode) as fh:
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    fh.write(chunk)
                    h.update(chunk)
                    got += len(chunk)
        info = {"name": name, "http_status": status, "bytes": got, "resumed_from": have if mode == "ab" else 0,
                "remote_total": int(total) if total and total.isdigit() else None}
        if max_bytes is not None:
            info["head"] = part.read_bytes()[:8]
            part.unlink()
            return info
        size = part.stat().st_size
        if expected_size is not None and size != expected_size:
            # Kaggle may serve a single large file zipped; unwrap it.
            if _is_zip(part) and name and not name.endswith(".zip"):
                with zipfile.ZipFile(part) as z:
                    inner = [i for i in z.infolist() if not i.is_dir()]
                    if len(inner) != 1 or inner[0].file_size != expected_size:
                        raise FetchError(f"{name}: zipped payload does not match the expected size")
                    with z.open(inner[0]) as src, open(dest, "wb") as out:
                        shutil.copyfileobj(src, out)
                part.unlink()
                return {**info, "status": "unzipped", "bytes": expected_size}
            raise FetchError(f"{name}: got {size} bytes, expected {expected_size}")
        os.replace(part, dest)
        return {**info, "status": "downloaded", "sha256": h.hexdigest() if mode == "wb" else None}


def _is_zip(path: Path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(4) == b"PK\x03\x04"


# ------------------------------------------------------------------ dataset layout
RECORD_RE = re.compile(r"^(?P<group>[^/]+)/(?P<record>[^/]+)/(?P<file>[^/]+)$")


def group_by_record(files: list[tuple[str, int]]) -> dict[str, list[tuple[str, int]]]:
    out: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for name, size in files:
        m = RECORD_RE.match(name)
        out[f"{m['group']}/{m['record']}" if m else "_other"].append((name, size))
    return dict(out)


def plan_sample(files: list[tuple[str, int]], n_records: int, seed: int = 0) -> list[tuple[str, int]]:
    """Every file of n_records records, spread round-robin across the top-level folders,
    plus every file that is not inside a record folder (dataset-level metadata)."""
    by_rec = group_by_record(files)
    groups: dict[str, list[str]] = defaultdict(list)
    for rec in sorted(by_rec):
        if rec != "_other":
            groups[rec.split("/")[0]].append(rec)
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    chosen: list[str] = []
    order = sorted(groups)
    while len(chosen) < n_records and any(groups[g] for g in order):
        for g in order:
            if groups[g] and len(chosen) < n_records:
                chosen.append(groups[g].pop())
    plan = list(by_rec.get("_other", []))
    for rec in chosen:
        plan += by_rec[rec]
    return plan


# ------------------------------------------------------------------ orchestration
def index_path(out: Path) -> Path:
    return out / "_fetch" / "files.json"


def load_or_list(client: KaggleClient, out: Path, refresh: bool = False) -> tuple[dict[str, Any], list]:
    p = index_path(out)
    if p.exists() and not refresh:
        d = json.loads(p.read_text())
        return d["meta"], [tuple(f) for f in d["files"]]
    meta = client.view()
    files = client.list_files()
    keep = {k: meta.get(k) for k in ("ref", "title", "totalBytes", "currentVersionNumber", "licenseName",
                                       "lastUpdated")}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": keep, "listed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             "files": files}))
    return keep, files


def fetch_files(client: KaggleClient, out: Path, plan: list[tuple[str, int]]) -> list[dict[str, Any]]:
    ledger = out / "_fetch" / "ledger.jsonl"
    results = []
    for i, (name, size) in enumerate(plan, 1):
        r = client.download(name, out / name, expected_size=size)
        r["name"] = name
        results.append(r)
        with open(ledger, "a") as fh:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "head"}) + "\n")
        if r["status"] != "exists":
            client.log(f"  [{i}/{len(plan)}] {r['status']:10s} {name} ({size} B)")
    return results


def fetch_archive(client: KaggleClient, out: Path, extract: bool = True) -> Path:
    """Whole dataset as one archive, resumable across interruptions, then extracted."""
    archive = out / "_fetch" / "ecg-image-database.zip"
    client.download(None, archive)
    if extract:
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)
    return archive
