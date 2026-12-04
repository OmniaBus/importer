"""Quantised heightfield for terrain.bin (tile format 0.4, ADR 0012).

Heights are stored as int16 little-endian: height = offset + value * step, with the step as
fine as the tile's height range allows (1 cm, else 2 cm) and the offset a multiple of the
step near the middle of the range. The importer quantises its own heights the same way, so
everything it places on the terrain matches what the game decodes.

On disk (`pack`) the values pass a 2-D predictor (W + N - NW, modulo 2^16) and one zstd
frame: smooth terrain leaves small residuals that compress well.
"""

from __future__ import annotations

import numpy as np
import zstandard

STEPS = (0.01, 0.02)  # m, tried in this order
MAX_STEP = STEPS[-1]
ZSTD_LEVEL = 19
_LO, _HI = np.iinfo(np.int16).min, np.iinfo(np.int16).max


class HeightRangeError(ValueError):
    """The heights cannot be stored as int16 with a step of at most MAX_STEP."""


def encode(h: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(int16 values, offset, step) for the height grid `h` (metres)."""
    h = np.asarray(h, np.float64)
    if h.size == 0 or not np.isfinite(h).all():
        raise HeightRangeError("terrain heights must be finite (and at least one sample)")
    lo, hi = float(h.min()), float(h.max())
    for step in STEPS:
        offset = round(round((lo + hi) / 2 / step) * step, 6)  # a multiple of the step, without float noise
        v = np.round((h - offset) / step)
        if v.min() >= _LO and v.max() <= _HI:
            return v.astype(np.int16), offset, step
    raise HeightRangeError(f"terrain height range {hi - lo:.1f} m exceeds what int16 with "
                           f"{MAX_STEP * 100:.0f} cm steps can hold ({(_HI - _LO) * MAX_STEP:.0f} m)")


def decode(values: np.ndarray, offset: float, step: float) -> np.ndarray:
    """Heights in metres (float32) from stored int16 values."""
    return (offset + np.asarray(values, np.float64) * step).astype(np.float32)


def _residuals(q: np.ndarray) -> np.ndarray:
    """q - (W + N - NW) modulo 2^16; missing neighbours (row 0, column 0) count as 0."""
    u = np.asarray(q, np.int16).view(np.uint16).astype(np.int64)
    p = np.pad(u, ((1, 0), (1, 0)))
    pred = p[1:, :-1] + p[:-1, 1:] - p[:-1, :-1]
    return ((u - pred) % 65536).astype(np.uint16).view(np.int16)


def residual_bytes(q: np.ndarray) -> bytes:
    """int16-le residuals of the 2-D predictor W + N - NW (encoding `int16-le-pred2d`)."""
    return _residuals(q).astype("<i2").tobytes()


def pack(q: np.ndarray) -> bytes:
    """terrain.bin.zst bytes: one zstd frame of `residual_bytes`."""
    return zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(residual_bytes(q))


def unpack(blob: bytes, width: int, depth: int) -> np.ndarray:
    """Inverse of `pack`: the int16 values (depth, width)."""
    expected = width * depth * 2
    # Check the size the frame claims before decompressing: never allocate more than the grid needs.
    try:
        claimed = zstandard.get_frame_parameters(blob).content_size
        if claimed not in (expected, zstandard.CONTENTSIZE_UNKNOWN):
            raise ValueError(f"terrain.bin holds {claimed} bytes, expected {expected}")
        raw = zstandard.ZstdDecompressor().decompress(blob, max_output_size=expected)
    except zstandard.ZstdError as e:  # corrupt, or more data than the grid holds
        raise ValueError(f"terrain.bin does not decompress to the expected {expected} bytes: {e}") from e
    if len(raw) != expected:
        raise ValueError(f"terrain.bin holds {len(raw)} bytes, expected {expected}")
    res = np.frombuffer(raw, "<i2").reshape(depth, width).view(np.uint16).astype(np.int64)
    # Undo the predictor: cumulative sums along both axes invert W + N - NW exactly (mod 2^16).
    return (np.cumsum(np.cumsum(res, axis=0), axis=1) % 65536).astype(np.uint16).view(np.int16)
