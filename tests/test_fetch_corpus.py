"""Unit tests for scripts/fetch_corpus.py (no real network access)."""

import hashlib
import importlib.util
import io
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

# scripts/ is not a package, so we load the module from its file path.
SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "fetch_corpus.py"
_spec = importlib.util.spec_from_file_location("fetch_corpus", SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
fetch_corpus = importlib.util.module_from_spec(_spec)
sys.modules["fetch_corpus"] = fetch_corpus
_spec.loader.exec_module(fetch_corpus)

TARGET = fetch_corpus.CorpusTarget(
    repo="owner/repo",
    commit="abc123",
    remote_path="README.md",
    local_relpath=Path("repo/README.md"),
)


def test_raw_url_builds_pinned_url() -> None:
    """raw_url joins base, repo, commit and path."""
    expected = "https://raw.githubusercontent.com/owner/repo/abc123/README.md"
    assert TARGET.raw_url == expected


def test_raw_url_strips_leading_slash() -> None:
    """A leading slash in remote_path does not create a double slash."""
    target = fetch_corpus.CorpusTarget("o/r", "sha", "/docs/a.md", Path("a.md"))
    assert target.raw_url.endswith("/o/r/sha/docs/a.md")


def test_compute_sha256_matches_hashlib(tmp_path: Path) -> None:
    """compute_sha256 returns the same digest as hashlib."""
    file_path = tmp_path / "sample.txt"
    file_path.write_bytes(b"hello world")
    expected = hashlib.sha256(b"hello world").hexdigest()
    assert fetch_corpus.compute_sha256(file_path) == expected


def test_download_file_returns_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """download_file returns the response body and sends header and timeout."""
    calls: dict[str, object] = {}

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        calls["request"] = request
        calls["timeout"] = timeout
        return io.BytesIO(b"fake content")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    result = fetch_corpus.download_file("https://example.com", timeout=5.0)
    assert result == b"fake content"
    assert calls["timeout"] == 5.0
    request = calls["request"]
    assert isinstance(request, urllib.request.Request)
    assert request.get_header("User-agent") == "month2-rag-manual-corpus-fetcher/1.0"


def test_write_manifest_lists_existing_files(tmp_path: Path) -> None:
    """The manifest contains metadata, hash and size of an existing file."""
    dest = tmp_path / TARGET.local_relpath
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"data")

    manifest_path = fetch_corpus.write_manifest(tmp_path, (TARGET,))
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert payload["files"] == [
        {
            "file": "repo/README.md",
            "repo": "owner/repo",
            "commit": "abc123",
            "remote_path": "README.md",
            "sha256": hashlib.sha256(b"data").hexdigest(),
            "size_bytes": 4,
        }
    ]


def test_write_manifest_skips_missing_files(tmp_path: Path) -> None:
    """A target without a local file is not listed in the manifest."""
    manifest_path = fetch_corpus.write_manifest(tmp_path, (TARGET,))
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["files"] == []


def test_fetch_corpus_downloads_and_writes_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing file is downloaded, saved and added to the manifest."""
    monkeypatch.setattr(fetch_corpus, "download_file", lambda *a, **k: b"new")

    count = fetch_corpus.fetch_corpus(raw_dir=tmp_path, targets=(TARGET,))

    assert count == 1
    assert (tmp_path / TARGET.local_relpath).read_bytes() == b"new"
    assert (tmp_path / "MANIFEST.json").is_file()


def test_fetch_corpus_skips_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing file is not downloaded again when overwrite is False."""
    dest = tmp_path / TARGET.local_relpath
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"old")

    def fail_download(*args: object, **kwargs: object) -> bytes:
        raise AssertionError("download_file should not be called")

    monkeypatch.setattr(fetch_corpus, "download_file", fail_download)
    count = fetch_corpus.fetch_corpus(raw_dir=tmp_path, targets=(TARGET,))

    assert count == 0
    assert dest.read_bytes() == b"old"


def test_fetch_corpus_overwrite_redownloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With overwrite=True an existing file is replaced."""
    dest = tmp_path / TARGET.local_relpath
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"old")
    monkeypatch.setattr(fetch_corpus, "download_file", lambda *a, **k: b"new")

    count = fetch_corpus.fetch_corpus(
        raw_dir=tmp_path, targets=(TARGET,), overwrite=True
    )

    assert count == 1
    assert dest.read_bytes() == b"new"


def test_fetch_corpus_handles_download_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A network error is caught and no file is written."""

    def broken_download(*args: object, **kwargs: object) -> bytes:
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(fetch_corpus, "download_file", broken_download)
    count = fetch_corpus.fetch_corpus(raw_dir=tmp_path, targets=(TARGET,))

    assert count == 0
    assert not (tmp_path / TARGET.local_relpath).exists()


def test_main_rejects_non_positive_timeout() -> None:
    """main returns exit code 2 when --timeout is 0."""
    assert fetch_corpus.main(["--timeout", "0"]) == 2


def test_parse_args_defaults() -> None:
    """parse_args uses the expected default values."""
    args = fetch_corpus.parse_args([])
    assert args.raw_dir == Path("data/raw")
    assert args.overwrite is False
    assert args.timeout == 30.0

def test_main_returns_one_when_files_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed download makes the script exit with code 1."""

    def broken_download(*args: object, **kwargs: object) -> bytes:
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(fetch_corpus, "download_file", broken_download)

    assert fetch_corpus.main(["--raw-dir", str(tmp_path)]) == 1
