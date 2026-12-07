"""Dataset fetcher logic, tested offline (no network): credentials, retries, URL encoding,
sample planning, resume and unzip. The live check is `ecgqg fetch-dataset probe|sample`."""

from __future__ import annotations

import io
import urllib.error
import zipfile
from email.message import Message

import pytest

from ecgqg.build import fetch as F
from ecgqg.build.dataset import discover

FILES = [(f"D{g}/D{g}_{r:06d}/D{g}_{r:06d}{suf}", 100)
         for g in range(3) for r in range(5) for suf in (".hea", ".dat", "_04.jpeg")]


def test_auth_header_forms(tmp_path):
    assert F.auth_header({"KAGGLE_KEY": "KGAT_abc"}, tmp_path / "none") == "Bearer KGAT_abc"
    assert F.auth_header({"KAGGLE_API_TOKEN": "KGAT_x"}, tmp_path / "none") == "Bearer KGAT_x"
    basic = F.auth_header({"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"}, tmp_path / "none")
    assert basic.startswith("Basic ")
    env = tmp_path / ".env"
    env.write_text('# comment\nexport KAGGLE_KEY="KGAT_fromfile"\n')
    assert F.auth_header({}, env) == "Bearer KGAT_fromfile"
    with pytest.raises(F.FetchError) as ei:
        F.auth_header({"KAGGLE_KEY": "legacykey"}, tmp_path / "none")
    assert "legacykey" not in str(ei.value)            # never echo a secret


class _Resp(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, headers: dict | None = None):
        super().__init__(body)
        self.status = status
        self.headers = Message()
        for k, v in (headers or {}).items():
            self.headers[k] = v


def _http_error(code: int, headers: dict | None = None) -> urllib.error.HTTPError:
    h = Message()
    for k, v in (headers or {}).items():
        h[k] = v
    return urllib.error.HTTPError("https://x", code, "err", h, io.BytesIO(b"busy"))


def test_retries_honour_retry_after(monkeypatch):
    calls, sleeps = [], []

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        if len(calls) < 3:
            raise _http_error(429, {"Retry-After": "7"})
        return _Resp(b'{"ok": true}')

    monkeypatch.setattr(F.urllib.request, "urlopen", fake_urlopen)
    c = F.KaggleClient("Bearer KGAT_t", sleep=sleeps.append, log=lambda *_: None)
    assert c.api_json("datasets/view/x/y") == {"ok": True}
    assert len(calls) == 3 and sleeps == [7.0, 7.0]


def test_gives_up_on_client_errors(monkeypatch):
    monkeypatch.setattr(F.urllib.request, "urlopen", lambda req, timeout: (_ for _ in ()).throw(_http_error(403)))
    c = F.KaggleClient("Bearer KGAT_t", sleep=lambda s: None, log=lambda *_: None)
    with pytest.raises(F.FetchError, match="HTTP 403"):
        c.api_json("datasets/view/x/y")


def test_file_path_is_one_encoded_segment_and_token_stays_on_kaggle(monkeypatch):
    seen = {}

    def fake_open(req, timeout):
        seen["url"], seen["auth"] = req.full_url, req.headers.get("Authorization")
        raise _http_error(302, {"Location": "https://storage.example/signed?sig=1"})

    monkeypatch.setattr(F._opener_noredirect, "open", fake_open)
    c = F.KaggleClient("Bearer KGAT_t", log=lambda *_: None)
    assert c.signed_url("D0/D0_000022/D0_000022.dat") == "https://storage.example/signed?sig=1"
    assert seen["url"].endswith("/datasets/download/physionet/ecg-image-database/D0%2FD0_000022%2FD0_000022.dat")
    assert seen["auth"] == "Bearer KGAT_t"


def test_download_resumes_and_verifies(monkeypatch, tmp_path):
    payload = b"0123456789" * 10
    dest = tmp_path / "a" / "f.dat"
    dest.parent.mkdir()
    (dest.parent / "f.dat.part").write_bytes(payload[:40])
    got_headers = {}
    monkeypatch.setattr(F.KaggleClient, "signed_url", lambda self, name=None: "https://storage.example/s")

    def fake_urlopen(req, timeout):
        got_headers.update(req.headers)
        assert "Authorization" not in req.headers          # signed URL is fetched without the token
        return _Resp(payload[40:], 206, {"Content-Range": "bytes 40-99/100"})

    monkeypatch.setattr(F.urllib.request, "urlopen", fake_urlopen)
    c = F.KaggleClient("Bearer KGAT_t", log=lambda *_: None)
    info = c.download("f.dat", dest, expected_size=100)
    assert info["status"] == "downloaded" and info["resumed_from"] == 40
    assert got_headers.get("Range") == "bytes=40-" and dest.read_bytes() == payload
    assert c.download("f.dat", dest, expected_size=100)["status"] == "exists"


def test_download_unwraps_a_zipped_single_file(monkeypatch, tmp_path):
    payload = b"x" * 500
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("big.jpeg", payload)
    monkeypatch.setattr(F.KaggleClient, "signed_url", lambda self, name=None: "https://storage.example/s")
    monkeypatch.setattr(F.urllib.request, "urlopen", lambda req, timeout: _Resp(buf.getvalue()))
    info = F.KaggleClient("Bearer KGAT_t", log=lambda *_: None).download("big.jpeg", tmp_path / "big.jpeg", 500)
    assert info["status"] == "unzipped" and (tmp_path / "big.jpeg").read_bytes() == payload


def test_size_mismatch_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(F.KaggleClient, "signed_url", lambda self, name=None: "https://storage.example/s")
    monkeypatch.setattr(F.urllib.request, "urlopen", lambda req, timeout: _Resp(b"short"))
    with pytest.raises(F.FetchError, match="expected 100"):
        F.KaggleClient("Bearer KGAT_t", log=lambda *_: None).download("f.dat", tmp_path / "f.dat", 100)
    assert not (tmp_path / "f.dat").exists()


def test_plan_sample_spreads_across_groups_and_takes_whole_records():
    plan = F.plan_sample(FILES, n_records=3, seed=0)
    recs = {n.rsplit("/", 1)[0] for n, _ in plan}
    assert len(recs) == 3 and {r.split("/")[0] for r in recs} == {"D0", "D1", "D2"}
    assert len(plan) == 9                                # every file of each chosen record
    assert F.plan_sample(FILES, 3, seed=0) == plan       # deterministic


def test_discover_reads_layout(tmp_path):
    for name, _ in FILES[:6]:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    (tmp_path / "D0" / "D0_000000" / "stray.txt").write_text("?")
    recs = discover(tmp_path)
    assert [r.record_id for r in recs] == ["D0_000000", "D0_000001"]
    assert recs[0].source == "ptbxl" and recs[0].images[0].variant == "04"
    assert recs[0].problems == ["unexpected file stray.txt"] and recs[1].problems == []
