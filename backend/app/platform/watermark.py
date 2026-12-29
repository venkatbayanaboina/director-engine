"""Invisible video watermark (FR-PLT-06, CMP-04): blind spread-transform dither modulation (STDM)
on block-DCT coefficients of the luma channel, in a resolution-independent canonical domain.

Design (robust to re-encoding and mild resizing, not to deliberate attacks — "robust-ish"):

1. Every frame's luma (Y of YCrCb) is resampled to a canonical 128×128 grid (`cv2.INTER_AREA`).
   Any later resize of the whole frame (any aspect) maps back onto the same grid.
   The resampling uses a Gaussian pre-filter of fixed width in *canonical* pixels (σ = 1.2), so the
   canonical image barely depends on the source resolution.
2. The grid is split into 8×8 blocks; per block the 9 low-frequency DCT-II coefficients with
   1 ≤ u+v ≤ 3 are used (2 304 positions). These are spatial periods of ≥ 50 output pixels at
   720p, which survive H.264/VP9 quantization and resampling.
3. A key-seeded permutation assigns the positions to the 80 coded bits (64-bit payload + CRC-16),
   ~29 positions each, with a ±1 chip sequence per position. For bit k the projection
   `p = <coefs, chip_k>/‖chip_k‖` is quantized onto the lattice `Δ·Z + d_k + b·Δ/2` (STDM) —
   so the host image does not interfere with detection (unlike additive spread spectrum).
4. The canonical-domain change is turned into pixels by inverse DCT and bilinear upsampling, added
   to the luma; because up/down sampling attenuates it, the embedding is iterated (closed loop)
   until the detector reads the intended lattice points on the frame itself.
5. Detection: per frame and bit the soft value `cos(2π·(p − d_k)/Δ)` (+1 → bit 0, −1 → bit 1) is
   averaged over frames; bits are the signs, the CRC-16 validates the payload.

Limitations (documented in docs/ops/production.md §Provenance): STDM is sensitive to strong
contrast/gain changes (> ~5 %), cropping (shifts the canonical grid) and heavy re-compression;
it is a complement to the C2PA manifest, never a replacement.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Final

import cv2
import numpy as np
import numpy.typing as npt

WATERMARK_VERSION: Final = "wm-stdm-1"
CANON: Final = 128
BLOCK: Final = 8
PAYLOAD_BITS: Final = 64
CRC_BITS: Final = 16
CODED_BITS: Final = PAYLOAD_BITS + CRC_BITS
DELTA: Final = 48.0
DEFAULT_KEY: Final = "director-engine-wm-v1"
_BAND: Final = tuple((u, v) for u in range(BLOCK) for v in range(BLOCK) if 1 <= u + v <= 3)

F64 = npt.NDArray[np.float64]
U8 = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class _Layout:
    bit_index: npt.NDArray[np.int64]  # (n_positions,) coded bit per position (flattened coef order)
    flat_pos: npt.NDArray[np.int64]  # (n_positions,) index into the flattened coefficient array
    chips: F64  # (n_positions,) ±1/sqrt(n_k) (unit-norm chip per bit)
    dither: F64  # (CODED_BITS,) in [0, Δ)


def _dct_matrix(n: int = BLOCK) -> F64:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0, :] = np.sqrt(1.0 / n)
    return np.asarray(m, dtype=np.float64)


_C: Final = _dct_matrix()


@lru_cache(maxsize=8)
def _layout(key: str) -> _Layout:
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    nb = CANON // BLOCK
    # flattened coefficient array has shape (nb, nb, 8, 8)
    flat = np.array(
        [
            ((bi * nb + bj) * BLOCK + u) * BLOCK + v
            for bi in range(nb)
            for bj in range(nb)
            for (u, v) in _BAND
        ],
        dtype=np.int64,
    )
    flat = rng.permutation(flat)
    bit_index = np.arange(flat.size, dtype=np.int64) % CODED_BITS
    counts = np.bincount(bit_index, minlength=CODED_BITS).astype(np.float64)
    chips = rng.choice(np.array([-1.0, 1.0]), size=flat.size) / np.sqrt(counts[bit_index])
    dither = rng.uniform(0.0, DELTA, size=CODED_BITS)
    return _Layout(
        bit_index=bit_index, flat_pos=flat, chips=np.asarray(chips, dtype=np.float64), dither=dither
    )


# ---------------------------------------------------------------- payload
def crc16(bits: npt.NDArray[np.int64] | list[int]) -> list[int]:
    """CRC-16/CCITT-FALSE over a bit list (MSB first) -> 16 bits."""
    reg = 0xFFFF
    for b in bits:
        top = ((reg >> 15) & 1) ^ int(b)
        reg = (reg << 1) & 0xFFFF
        if top:
            reg ^= 0x1021
    return [(reg >> (15 - i)) & 1 for i in range(16)]


def payload_bits(payload: int) -> list[int]:
    if not 0 <= payload < 1 << PAYLOAD_BITS:
        raise ValueError("payload must be a 64-bit unsigned integer")
    bits = [(payload >> (PAYLOAD_BITS - 1 - i)) & 1 for i in range(PAYLOAD_BITS)]
    return bits + crc16(bits)


def bits_to_int(bits: list[int]) -> int:
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def make_payload(render_id: str, issuer: str) -> int:
    """64-bit payload: 16-bit issuer hash ‖ 48-bit render-id hash."""
    iss = int.from_bytes(hashlib.sha256(issuer.encode()).digest()[:2], "big")
    rid = int.from_bytes(hashlib.sha256(render_id.encode()).digest()[:6], "big")
    return (iss << 48) | rid


def issuer_tag(issuer: str) -> int:
    return int.from_bytes(hashlib.sha256(issuer.encode()).digest()[:2], "big")


# ---------------------------------------------------------------- transforms
CANON_SIGMA: Final = 1.2  # pre-filter σ in canonical pixels


def _canon(y: F64) -> F64:
    """Luma -> canonical grid with a Gaussian pre-filter of fixed size *in canonical pixels*, so the
    result barely depends on the source resolution (the basis of resize robustness)."""
    h, w = y.shape
    if w > 4 * CANON or h > 4 * CANON:  # cheap area pre-shrink; the Gaussian dominates the response
        w, h = min(w, 4 * CANON), min(h, 4 * CANON)
        y = np.asarray(cv2.resize(y, (w, h), interpolation=cv2.INTER_AREA), dtype=np.float64)
    blurred = cv2.GaussianBlur(y, (0, 0), sigmaX=CANON_SIGMA * w / CANON, sigmaY=CANON_SIGMA * h / CANON)
    return np.asarray(cv2.resize(blurred, (CANON, CANON), interpolation=cv2.INTER_LINEAR), dtype=np.float64)


def _block_dct(img: F64) -> F64:
    nb = CANON // BLOCK
    blocks = img.reshape(nb, BLOCK, nb, BLOCK).transpose(0, 2, 1, 3)
    return np.asarray(_C @ blocks @ _C.T, dtype=np.float64)


def _block_idct(coefs: F64) -> F64:
    nb = CANON // BLOCK
    blocks = _C.T @ coefs @ _C
    return np.asarray(blocks.transpose(0, 2, 1, 3).reshape(nb * BLOCK, nb * BLOCK), dtype=np.float64)


def _projections(y: F64, lay: _Layout) -> F64:
    coefs = _block_dct(_canon(y)).reshape(-1)
    contrib = coefs[lay.flat_pos] * lay.chips
    return np.bincount(lay.bit_index, weights=contrib, minlength=CODED_BITS)


def _luma(rgb: U8) -> tuple[F64, npt.NDArray[np.float32]]:
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    return ycc[..., 0].astype(np.float64), ycc


def _targets(p: F64, bits: npt.NDArray[np.int64], lay: _Layout) -> F64:
    offset = lay.dither + bits * (DELTA / 2.0)
    return np.asarray(np.round((p - offset) / DELTA) * DELTA + offset, dtype=np.float64)


def embed_frame(rgb: U8, payload: int, key: str = DEFAULT_KEY, iterations: int = 4) -> U8:
    """Watermark one RGB uint8 frame (H×W×3). Returns a new frame."""
    lay = _layout(key)
    bits = np.asarray(payload_bits(payload), dtype=np.int64)
    y0, ycc = _luma(rgb)
    h, w = y0.shape
    y = y0.copy()
    target = _targets(_projections(y, lay), bits, lay)
    for _ in range(iterations):
        err = target - _projections(y, lay)
        if float(np.max(np.abs(err))) < DELTA * 0.05:
            break
        dc = np.zeros(CANON * CANON, dtype=np.float64)
        np.add.at(dc, lay.flat_pos, err[lay.bit_index] * lay.chips)
        delta = _block_idct(dc.reshape(CANON // BLOCK, CANON // BLOCK, BLOCK, BLOCK))
        up = cv2.resize(delta, (w, h), interpolation=cv2.INTER_LINEAR)
        y = np.clip(y + up, 0.0, 255.0)
        y = np.round(y)  # the frame is stored as 8-bit; embed against what the detector will see
    ycc[..., 0] = y.astype(np.float32)
    out = cv2.cvtColor(np.clip(np.rint(ycc), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)
    return np.asarray(out, dtype=np.uint8)


def frame_soft_bits(rgb: U8, key: str = DEFAULT_KEY) -> F64:
    """Soft bit values in [-1, 1] (+1 → bit 0, −1 → bit 1) for one frame."""
    lay = _layout(key)
    y, _ = _luma(rgb)
    p = _projections(y, lay)
    return np.asarray(np.cos(2.0 * np.pi * (p - lay.dither) / DELTA), dtype=np.float64)


@dataclass(frozen=True)
class Detection:
    detected: bool
    payload: int | None
    crc_ok: bool
    confidence: float  # mean |soft| over the 80 coded bits, 0 (noise) … 1 (clean)
    frames_used: int
    bits: list[int]

    def payload_hex(self) -> str | None:
        return None if self.payload is None else f"{self.payload:016x}"


def detect_frames(frames: list[U8], key: str = DEFAULT_KEY, expected: int | None = None) -> Detection:
    if not frames:
        return Detection(False, None, False, 0.0, 0, [])
    soft = np.mean([frame_soft_bits(f, key) for f in frames], axis=0)
    bits = [int(s < 0) for s in soft]
    data, crc = bits[:PAYLOAD_BITS], bits[PAYLOAD_BITS:]
    crc_ok = crc16(data) == crc
    payload = bits_to_int(data)
    confidence = float(np.mean(np.abs(soft)))
    if expected is not None:
        exp_bits = payload_bits(expected)
        agree = sum(int(a == b) for a, b in zip(exp_bits, bits, strict=True)) / CODED_BITS
        detected = agree >= 0.9
    else:
        detected = crc_ok
    return Detection(detected, payload if crc_ok else None, crc_ok, confidence, len(frames), bits)
