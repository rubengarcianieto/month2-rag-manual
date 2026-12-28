"""Download reproducible sample files from public reference repositories."""

import argparse
import hashlib
import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RAW_GITHUB_BASE = "https://raw.githubusercontent.com"
DEFAULT_RAW_DIR = Path("data/raw")
MANIFEST_FILENAME = "MANIFEST.json"


@dataclass(frozen=True)
class CorpusTarget:
    """Pinned source file descriptor for reproducible corpus downloads."""

    repo: str
    commit: str
    remote_path: str
    local_relpath: Path

    @property
    def raw_url(self) -> str:
        """Build the raw GitHub URL pinned to an immutable commit SHA."""
        clean_path = self.remote_path.lstrip("/")
        return f"{RAW_GITHUB_BASE}/{self.repo}/{self.commit}/{clean_path}"


# Replace each placeholder with the full 40-character commit SHA from the target repo.
TARGETS: tuple[CorpusTarget, ...] = (
    CorpusTarget(
        repo="liyedanpdx/llm-python-patterns",
        commit="27fbcd9a6f80b8ad1a8876b72550a270d3b8ed87",
        remote_path="README.md",
        local_relpath=Path("llm-python-patterns/README.md"),
    ),
    CorpusTarget(
        repo="hemantsingh443/blackboard-core",
        commit="8430318b4a7a491beeb2188af2a389b6981530f6",
        remote_path="README.md",
        local_relpath=Path("blackboard-core/README.md"),
    ),
    CorpusTarget(
        repo="rishabbahal9/local-RAG-FAISS",
        commit="99a56c569b039a92b314c68093ef3dbb6dd16fa4",
        remote_path="README.md",
        local_relpath=Path("local-RAG-FAISS/README.md"),
    ),
)


def compute_sha256(file_path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, timeout: float = 30.0) -> bytes:
    """Download content from a URL and return the raw bytes."""
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "month2-rag-manual-corpus-fetcher/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def write_manifest(
    raw_dir: Path,
    targets: tuple[CorpusTarget, ...],
) -> Path:
    """Write SHA-256 hashes and provenance metadata for downloaded corpus files."""
    entries: list[dict[str, object]] = []
    for target in targets:
        dest = raw_dir / target.local_relpath
        if not dest.is_file():
            continue
        entries.append(
            {
                "file": target.local_relpath.as_posix(),
                "repo": target.repo,
                "commit": target.commit,
                "remote_path": target.remote_path,
                "sha256": compute_sha256(dest),
                "size_bytes": dest.stat().st_size,
            }
        )

    manifest_path = raw_dir / MANIFEST_FILENAME
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "files": entries,
    }
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def fetch_corpus(
    raw_dir: Path = DEFAULT_RAW_DIR,
    targets: tuple[CorpusTarget, ...] = TARGETS,
    overwrite: bool = False,
    timeout: float = 30.0,
) -> int:
    """Fetch pinned corpus targets into raw_dir and update MANIFEST.json."""
    downloaded_count = 0
    for target in targets:
        dest = raw_dir / target.local_relpath
        if dest.exists() and not overwrite:
            print(f"[SKIP] Already exists: {dest}")
            continue

        try:
            content = download_file(target.raw_url, timeout=timeout)
        except OSError as exc:
            print(f"[SKIP] Failed to download {target.raw_url}: {exc}", file=sys.stderr)
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        downloaded_count += 1
        print(f"[OK] Downloaded: {dest}")

    manifest_path = write_manifest(raw_dir, targets)
    print(f"[OK] Wrote manifest: {manifest_path}")
    return downloaded_count


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the corpus fetcher."""
    parser = argparse.ArgumentParser(
        description="Download reproducible sample files into data/raw/."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Target directory for raw corpus files and MANIFEST.json.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Network timeout in seconds per request.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    if args.timeout <= 0:
        print("Error: --timeout must be greater than 0.", file=sys.stderr)
        return 2

    downloaded = fetch_corpus(
        raw_dir=args.raw_dir,
        targets=TARGETS,
        overwrite=args.overwrite,
        timeout=args.timeout,
    )
    print(f"Done. Newly downloaded files: {downloaded}/{len(TARGETS)}")

    missing = [
        target
        for target in TARGETS
        if not (args.raw_dir / target.local_relpath).is_file()
    ]
    if missing:
        print(f"Missing {len(missing)} file(s).", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
