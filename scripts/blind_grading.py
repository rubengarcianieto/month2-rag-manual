"""Blind grading helper: mix answers from several runs and map grades back."""

import json
import random
import sys
from pathlib import Path

SHEET = Path("eval/grading_sheet.json")
KEY = Path("eval/grading_key.json")
SEED = 42


def _load_records(file: Path) -> list[dict[str, object]]:
    """Load records from either a JSONL file or a JSON list file."""
    text = file.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"{file} must contain a JSON list or JSONL rows.")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _write_records(file: Path, items: list[dict[str, object]], as_jsonl: bool) -> None:
    """Write records back preserving JSONL or JSON list format."""
    if as_jsonl:
        rows = (json.dumps(item, ensure_ascii=False) for item in items)
        content = "\n".join(rows) + "\n"
    else:
        content = json.dumps(items, indent=2, ensure_ascii=False)
    file.write_text(content, encoding="utf-8")


def make_sheet(files: list[Path]) -> None:
    """Shuffle all answers together and hide which run wrote each one."""
    entries: list[tuple[Path, int, dict[str, object]]] = []
    for file in files:
        items = _load_records(file)
        for index, item in enumerate(items):
            entries.append((file, index, item))

    random.Random(SEED).shuffle(entries)
    sheet: list[dict[str, object]] = []
    key: dict[str, list[object]] = {}
    for number, (file, index, item) in enumerate(entries, start=1):
        row_id = f"r{number:03d}"
        key[row_id] = [str(file), index]
        sheet.append(
            {
                "id": row_id,
                "question": item["question"],
                "expected_sources": item.get("expected_sources", []),
                "answer": item["answer"],
                "grade": None,
            }
        )
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    SHEET.write_text(json.dumps(sheet, indent=2, ensure_ascii=False), encoding="utf-8")
    KEY.write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(f"Wrote {len(sheet)} rows to {SHEET}. Grade them, then run: apply")


def apply_grades() -> None:
    """Copy the grades from the sheet back into the original answer files."""
    sheet = json.loads(SHEET.read_text(encoding="utf-8"))
    key = json.loads(KEY.read_text(encoding="utf-8"))
    runs: dict[str, list[dict[str, object]]] = {}
    jsonl_flags: dict[str, bool] = {}

    for row in sheet:
        if row["grade"] is None:
            raise ValueError(f"Row {row['id']} has no grade yet.")
        file_name, index = key[row["id"]]
        if file_name not in runs:
            path = Path(file_name)
            raw = path.read_text(encoding="utf-8").strip()
            jsonl_flags[file_name] = not raw.startswith("[")
            runs[file_name] = _load_records(path)
        runs[file_name][index]["grade"] = row["grade"]

    for file_name, items in runs.items():
        _write_records(Path(file_name), items, as_jsonl=jsonl_flags[file_name])
        grades = [item["grade"] for item in items]
        mean = sum(grades) / len(grades)
        print(f"{file_name}: mean grade {mean:.2f} over {len(grades)} answers")


def main() -> None:
    """Dispatch the 'make' and 'apply' commands."""
    command, *rest = sys.argv[1:] or ["help"]
    if command == "make":
        if not rest:
            sys.exit("Usage: blind_grading.py make FILE... | apply")
        make_sheet([Path(name) for name in rest])
    elif command == "apply":
        apply_grades()
    else:
        sys.exit("Usage: blind_grading.py make FILE... | apply")


if __name__ == "__main__":
    main()
