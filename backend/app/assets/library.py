"""Asset library access (FR-AST-02/03/04).

Loads `assets_library/index.json` (procedural CC0 library built by `assets_library/build_library.py`).
Override the location with env `DE_ASSETS_LIBRARY` (directory containing index.json).

`best_match(category, name)` (FR-AST-03) is deterministic:
1. candidates = items whose category equals the object's category; if none, items of an equivalent
   category (`prop.tree` ≡ `nature.tree`, `prop.rock` ≡ `nature.rock`, `structure.wall` → walls, …);
2. score each candidate by token overlap between the object's name (+ category leaf) and the item's
   name + tags (simple singularization, stop words removed); ties broken by index order, so the first
   item of a category is its default variant;
3. a known category without library items -> None (keep the primitive). Only for the catch-all
   `misc.other` (and unknown categories) fall back to all items, requiring at least one matching name
   token, else None.
The caller decides whether to apply the match; the primitive stays available (switch back).
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.categories import is_known

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIR = REPO_ROOT / "assets_library"

CATEGORY_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "prop.tree": ("nature.tree",),
    "nature.tree": ("prop.tree",),
    "prop.rock": ("nature.rock",),
    "nature.rock": ("prop.rock",),
    "prop.plant": ("nature.bush",),
    "nature.bush": ("prop.plant",),
    "light_fixture.lamp": ("prop.streetlamp",),
    "prop.streetlamp": ("light_fixture.lamp",),
    "vehicle.motorbike": ("vehicle.bike",),
    "vehicle.bike": ("vehicle.motorbike",),
    "character.creature": ("character.animal",),
}

_STOP = {"a", "an", "the", "of", "with", "and", "in", "on", "old", "new", "big", "small", "large", "tiny"}


class LibraryItem(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    asset_id: str
    name: str
    category: str
    tags: list[str] = Field(default_factory=list)
    license: str
    author: str
    source_url: str
    checked_on: str
    glb_path: str
    content_hash: str
    dimensions: list[float]

    def attribution(self) -> dict[str, str]:
        """Entry for glTF `asset.extras.attributions` (FR-AST-04)."""
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "license": self.license,
            "author": self.author,
            "source_url": self.source_url,
        }


class LibraryIndex(BaseModel):
    model_config = ConfigDict(extra="ignore")
    version: str
    items: list[LibraryItem]


def _singular(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("es") and tok[-3] in "sxz":
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokens(text: str) -> set[str]:
    raw = re.findall(r"[a-z0-9]+", text.lower().replace("-", " ").replace("_", " "))
    return {_singular(t) for t in raw if t not in _STOP}


class AssetLibrary:
    def __init__(self, root: Path) -> None:
        self.root = root
        index_path = root / "index.json"
        self.index = LibraryIndex.model_validate_json(index_path.read_text(encoding="utf-8"))
        self._by_id = {it.asset_id: it for it in self.index.items}
        self._toks = {
            it.asset_id: tokens(it.name) | {_singular(t) for tag in it.tags for t in tokens(tag)}
            for it in self.index.items
        }

    @property
    def version(self) -> str:
        return self.index.version

    @property
    def items(self) -> list[LibraryItem]:
        return list(self.index.items)

    def get(self, asset_id: str) -> LibraryItem | None:
        return self._by_id.get(asset_id)

    def glb_path(self, asset_id: str) -> Path:
        it = self._by_id.get(asset_id)
        if it is None:
            raise KeyError(asset_id)
        p = (self.root / it.glb_path).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"glb_path of {asset_id} escapes the library root")
        return p

    def search(self, category: str | None = None, q: str | None = None) -> list[LibraryItem]:
        """Items filtered by exact category and/or query tokens (all query tokens must match)."""
        out = [it for it in self.index.items if category is None or it.category == category]
        if q:
            qt = tokens(q)
            out = [it for it in out if qt <= self._toks[it.asset_id] | tokens(it.category)]
        return out

    def _score(self, it: LibraryItem, want: set[str]) -> int:
        return len(want & self._toks[it.asset_id])

    def best_match(self, category: str, name: str) -> LibraryItem | None:
        leaf = category.rsplit(".", 1)[-1]
        want = tokens(name)
        # misc.other is a catch-all: never hand out an arbitrary misc item, require a name match
        cands = [it for it in self.index.items if it.category == category and category != "misc.other"]
        if not cands:
            eq = CATEGORY_EQUIVALENTS.get(category, ())
            cands = [it for it in self.index.items if it.category in eq]
        if cands:
            want_cat = want | ({leaf} if leaf != "other" else set())
            best = max(enumerate(cands), key=lambda p: (self._score(p[1], want_cat), -p[0]))
            return best[1]
        # a specific (known) category without library items: keep the primitive rather than borrow an
        # asset from another category (a "warehouse" building must not become a pallet)
        if category != "misc.other" and is_known(category):
            return None
        # catch-all / unknown category: name/tag similarity over everything, at least one token
        scored = [(self._score(it, want), -i, it) for i, it in enumerate(self.index.items)]
        top = max(scored, key=lambda s: (s[0], s[1]), default=None)
        if top is None or top[0] == 0:
            return None
        return top[2]


def library_root() -> Path:
    env = os.environ.get("DE_ASSETS_LIBRARY")
    return Path(env) if env else DEFAULT_DIR


@lru_cache(maxsize=4)
def _load(root: str) -> AssetLibrary:
    return AssetLibrary(Path(root))


def get_library() -> AssetLibrary:
    return _load(str(library_root()))


def search(category: str | None = None, q: str | None = None) -> list[LibraryItem]:
    return get_library().search(category=category, q=q)


def get(asset_id: str) -> LibraryItem | None:
    return get_library().get(asset_id)


def best_match(category: str, name: str) -> LibraryItem | None:
    return get_library().best_match(category, name)


def glb_path(asset_id: str) -> Path:
    return get_library().glb_path(asset_id)
