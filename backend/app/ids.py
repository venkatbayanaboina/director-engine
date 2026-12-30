"""Prefixed, sortable, ULID-like ids (docs/06 §1): `<prefix>_<26 Crockford base32 chars>`.

128 bits = 48-bit millisecond timestamp + 80 random bits, lower-case Crockford base32. Ids made in
the same millisecond increment the random part, so ids from one process sort in creation order.
"""

from __future__ import annotations

import re
import secrets
import threading
import time
from typing import Final

ALPHABET: Final = "0123456789abcdefghjkmnpqrstvwxyz"  # Crockford base32, lower case
# lks = look draft set (Q6)
PREFIXES: Final = frozenset({"prj", "scn", "lck", "job", "rnd", "pas", "req", "llm", "scr", "ast", "lks"})
_BODY_LEN: Final = 26
_RAND_BITS: Final = 80
_ID_RE: Final = re.compile(r"^([a-z]{3})_([0-9a-hjkmnp-tv-z]{26})$")

_lock = threading.Lock()
_last_ms = -1
_last_rand = 0


def _encode(value: int) -> str:
    chars = []
    for _ in range(_BODY_LEN):
        chars.append(ALPHABET[value & 31])
        value >>= 5
    return "".join(reversed(chars))


def new_id(prefix: str) -> str:
    """New id such as `prj_01jh2x…`. Raises ValueError for an unknown prefix."""
    global _last_ms, _last_rand
    if prefix not in PREFIXES:
        raise ValueError(f"unknown id prefix '{prefix}'")
    with _lock:
        ms = time.time_ns() // 1_000_000
        if ms <= _last_ms:
            ms = _last_ms
            rand = _last_rand + 1
            if rand >= 1 << _RAND_BITS:
                ms += 1
                rand = secrets.randbits(_RAND_BITS - 1)
        else:
            rand = secrets.randbits(_RAND_BITS - 1)  # headroom for same-ms increments
        _last_ms, _last_rand = ms, rand
    return f"{prefix}_{_encode((ms << _RAND_BITS) | rand)}"


def is_id(value: str, prefix: str | None = None) -> bool:
    m = _ID_RE.match(value)
    if m is None:
        return False
    return prefix is None or m.group(1) == prefix


def id_timestamp_ms(value: str) -> int:
    m = _ID_RE.match(value)
    if not m:
        raise ValueError(f"not an id: {value!r}")
    n = 0
    for ch in m.group(2):
        n = n * 32 + ALPHABET.index(ch)
    return n >> _RAND_BITS
