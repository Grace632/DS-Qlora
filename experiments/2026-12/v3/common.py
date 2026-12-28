"""Shared local paths. No model or network dependencies."""
import csv
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
DS = HERE.parent / "deepseek"
STAGE = HERE.parent / "v3_pilot/stage7000"
RUNS = HERE / "runs"
sys.path.insert(1, str(DS / "src"))


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def records(path):
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    text = path.read_text("utf-8-sig").strip()
    return json.loads(text) if text.startswith("[") else [
        json.loads(line) for line in text.splitlines() if line.strip()]


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", "utf-8", newline="\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def norm(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def check_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError(f"Invalid name: {name}")
    return name


def schedule(rows):
    # One GPU, effective batch 8. Round half epochs up, always include the end.
    steps = (rows + 7) // 8
    return [(steps * i + 1) // 2 for i in range(1, 5)]
