"""Shared helpers for the training package: repo paths, the eval scorer module, hashing, English helpers."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
EVAL_DIR = ROOT / "eval"
TRAINING_DIR = ROOT / "training"
for _p in (str(BACKEND), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCORER_MODULE = "de_eval_scorer"


def load_scorer() -> ModuleType:
    """eval/scorer.py as a module (shared name with the tests, so it is loaded once)."""
    mod = sys.modules.get(SCORER_MODULE)
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(SCORER_MODULE, EVAL_DIR / "scorer.py")
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError("cannot load eval/scorer.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[SCORER_MODULE] = mod
    spec.loader.exec_module(mod)
    return mod


def compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def sha256_files(paths: Iterable[Path]) -> str:
    """Hash of several files (name + content hash, sorted by name)."""
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda q: q.name):
        h.update(p.name.encode("utf-8"))
        h.update(sha256_file(p).encode("utf-8"))
    return "sha256:" + h.hexdigest()


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, gz: bool) -> int:
    """Write rows as JSONL (gzip with mtime 0, so identical rows give identical bytes). Returns row count."""
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    if gz:
        with (
            path.open("wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as zf,
            io.TextIOWrapper(zf, encoding="utf-8", newline="\n") as fh,
        ):
            for row in rows:
                fh.write(compact_json(row) + "\n")
                n += 1
    else:
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(compact_json(row) + "\n")
                n += 1
    return n


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                if isinstance(row, dict):
                    yield row


# ---------------------------------------------------------------- English helpers
NUMBER_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
)
_IRREGULAR = {
    "man": "men",
    "woman": "women",
    "child": "children",
    "person": "people",
    "shelf": "shelves",
    "bookshelf": "bookshelves",
    "cactus": "cacti",
    "sheep": "sheep",
    "deer": "deer",
    "fish": "fish",
    "police officer": "police officers",
}


ORDINALS = (
    "zeroth",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
)


def ordinal(n: int) -> str:
    return ORDINALS[n] if 0 <= n < len(ORDINALS) else f"{n}th"


def number_word(n: int) -> str:
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else str(n)


def plural(noun: str) -> str:
    if noun in _IRREGULAR:
        return _IRREGULAR[noun]
    head, _, last = noun.rpartition(" ")
    if last in _IRREGULAR:
        return f"{head} {_IRREGULAR[last]}".strip()
    if last.endswith(("s", "x", "z", "ch", "sh")):
        word = last + "es"
    elif last.endswith("y") and last[-2:-1] not in ("a", "e", "i", "o", "u"):
        word = last[:-1] + "ies"
    else:
        word = last + "s"
    return f"{head} {word}".strip()


def article(phrase: str) -> str:
    if phrase[:1].isdigit():
        return "an" if phrase.startswith(("8", "11 ", "11mm", "18 ", "18mm")) else "a"
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def with_article(phrase: str) -> str:
    return f"{article(phrase)} {phrase}"


def join_list(items: list[str], conj: str = "and") -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" {conj} " + items[-1]


def fmt_num(x: float) -> str:
    """2.0 -> '2', 1.5 -> '1.5'."""
    return f"{x:g}"
