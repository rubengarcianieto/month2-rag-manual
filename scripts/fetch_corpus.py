"""Download sample files from public reference repositories into data/raw."""

from __future__ import annotations

import argparse
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_RAW_DIR = Path("data/raw")

TARGETS: list[tuple[str, str, str]] = [
    ("liyedanpdx", "llm-python-patterns", "README.md"),
    ("liyedanpdx", "llm-python-patterns", "config.py"),
    ("liyedanpdx", "llm-python-patterns", "claudecode_templates/README.md"),
    (
        "liyedanpdx",
        "llm-python-patterns",
        "claudecode_templates/llm_pattern_decision_guide.md",
    ),
    ("hemantsingh443", "blackboard-core", "README.md"),
    ("hemantsingh443", "blackboard-core", "examples/__init__.py"),
    ("hemantsingh443", "blackboard-core", "examples/coding_agent.py"),
    ("hemantsingh443", "blackboard-core", "examples/competitor_analysis.py"),
    ("hemantsingh443", "blackboard-core", "examples/research_assistant.py"),
    ("hemantsingh443", "blackboard-core", "examples/resume_screener.py"),
    ("rishabbahal9", "local-RAG-FAISS", "Readme.md"),
]


def download_file(url: str, dest: Path, timeout: float = 15.0) -> bool:
    """Download a single file from URL to dest. Returns True on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "month2-rag-manual-corpus-fetcher"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content = response.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"[SKIP] {url} -> {exc}")
        return False

    dest.write_bytes(content)
    print(f"[OK]   {dest} ({len(content)} bytes)")
    return True


def fetch_corpus(
    raw_dir: Path = DEFAULT_RAW_DIR,
    branch: str = "main",
    overwrite: bool = False,
) -> None:
    """Download configured sample files into raw_dir."""
    downloaded = 0
    for owner, repo, rel_path in TARGETS:
        dest = raw_dir / owner / repo / rel_path
        if dest.exists() and not overwrite:
            print(f"[EXISTS] {dest} (use --overwrite to re-download)")
            continue
        url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{rel_path}"
        if download_file(url, dest):
            downloaded += 1

    print(f"Done. Newly downloaded files: {downloaded}/{len(TARGETS)}")


def main() -> None:
    """Parse CLI arguments and fetch the sample corpus."""
    parser = argparse.ArgumentParser(
        description="Download public sample files for month2-rag-manual."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Destination directory for downloaded files (default: data/raw)",
    )
    parser.add_argument(
        "--branch",
        default="main",
        help="Repository branch name on GitHub (default: main)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing local files",
    )
    args = parser.parse_args()
    fetch_corpus(raw_dir=args.raw_dir, branch=args.branch, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
