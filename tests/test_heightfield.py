import numpy as np
import pytest

import zstandard

from omniabus_importer.heightfield import MAX_STEP, HeightRangeError, decode, encode, pack, unpack


def test_small_range_uses_centimetres_and_round_trips_within_half_a_step():
    h = np.random.default_rng(1).uniform(-25.0, 268.0, (40, 30)).astype(np.float32)
    values, offset, step = encode(h)
    assert values.dtype == np.int16 and values.shape == h.shape
    assert step == 0.01
    assert offset == pytest.approx(round(offset / step) * step)  # offset is a multiple of the step
    assert np.abs(decode(values, offset, step) - h).max() <= step / 2 + 1e-4


def test_large_range_falls_back_to_two_centimetres():
    h = np.array([[-300.0, 0.0], [400.0, 900.0]], np.float32)  # 1200 m: too much for 1 cm
    values, offset, step = encode(h)
    assert step == MAX_STEP == 0.02
    assert np.abs(decode(values, offset, step) - h).max() <= step / 2 + 1e-4


def test_full_int16_range_is_usable_at_the_extremes():
    span = 65535 * 0.01 - 0.02
    h = np.array([[0.0, span]], np.float32)
    values, offset, step = encode(h)
    assert step == 0.01
    assert np.abs(decode(values, offset, step) - h).max() <= step / 2 + 1e-3


def test_range_beyond_two_centimetre_steps_is_rejected():
    with pytest.raises(HeightRangeError, match="1400.0 m"):
        encode(np.array([[0.0, 1400.0]], np.float32))


def test_non_finite_heights_are_rejected():
    with pytest.raises(HeightRangeError, match="finite"):
        encode(np.array([[0.0, np.nan]], np.float32))
    with pytest.raises(HeightRangeError, match="finite"):
        encode(np.zeros((0, 0), np.float32))


def test_flat_terrain_encodes_to_zero():
    values, offset, step = encode(np.full((3, 3), 12.345, np.float32))
    assert step == 0.01 and abs(offset - 12.345) <= 0.0051
    assert len(np.unique(values)) == 1 and abs(int(values[0, 0])) <= 1
    assert np.allclose(decode(values, offset, step), 12.345, atol=0.006)


def test_encoding_is_deterministic_and_decode_is_float32():
    h = np.linspace(-3, 7, 100, dtype=np.float32).reshape(10, 10)
    a, b = encode(h), encode(h.copy())
    assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]
    assert decode(*a).dtype == np.float32


def _reference_residuals(q: np.ndarray) -> np.ndarray:
    """Contract tile-0.4, written as plainly as possible: pred = W + N - NW, missing = 0, mod 2^16."""
    d, w = q.shape
    out = np.zeros((d, w), np.int64)
    for r in range(d):
        for c in range(w):
            west = int(q[r, c - 1]) if c else 0
            north = int(q[r - 1, c]) if r else 0
            nw = int(q[r - 1, c - 1]) if r and c else 0
            out[r, c] = (int(q[r, c]) - (west + north - nw)) % 65536
    return out.astype(np.uint16).view(np.int16)


def test_pack_is_one_zstd_frame_of_predicted_residuals():
    q = np.random.default_rng(3).integers(-32768, 32768, (7, 9)).astype(np.int16)  # forces wrap-around
    blob = pack(q)
    params = zstandard.get_frame_parameters(blob)
    assert params.content_size == q.size * 2
    raw = zstandard.ZstdDecompressor().decompress(blob)
    assert np.array_equal(np.frombuffer(raw, "<i2").reshape(q.shape), _reference_residuals(q))
    assert np.array_equal(unpack(blob, 9, 7), q)


def test_smooth_terrain_packs_small():
    x = np.linspace(0, 6 * np.pi, 300)
    h = (40 * np.sin(x)[None, :] + 25 * np.cos(x)[:, None]).astype(np.float32)
    q, offset, step = encode(h)
    blob = pack(q)
    assert len(blob) < q.nbytes / 4
    assert np.array_equal(unpack(blob, 300, 300), q)


def test_unpack_rejects_a_wrong_size():
    blob = pack(np.zeros((4, 4), np.int16))
    with pytest.raises(ValueError, match="32 bytes"):
        unpack(blob, 5, 4)


def test_unpack_without_content_size_in_the_frame():
    q = np.arange(12, dtype=np.int16).reshape(3, 4)
    raw = pack(q)
    plain = zstandard.ZstdCompressor(write_content_size=False).compress(
        zstandard.ZstdDecompressor().decompress(raw))
    assert zstandard.get_frame_parameters(plain).content_size == zstandard.CONTENTSIZE_UNKNOWN
    assert np.array_equal(unpack(plain, 4, 3), q)
    with pytest.raises(ValueError, match="expected 12"):  # too short: the decoder never grows past 12 bytes
        unpack(plain, 3, 2)
    with pytest.raises(ValueError, match="24 bytes, expected 30"):  # the frame ends before the grid is full
        unpack(plain, 5, 3)
    with pytest.raises(ValueError, match="expected 24"):
        unpack(b"not zstd at all", 4, 3)
