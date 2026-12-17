"""Image helpers. Qwen2.5-VL turns every 28x28 pixel block into one LLM token
(14 px patches, 2x2 merge), so an image of size (w, h) with w, h multiples of 28 costs
exactly (w/28) * (h/28) tokens. We always hand the processor images whose sides are
already multiples of 28, so it never resizes them again and we know the cost exactly."""
import math

import numpy as np
from PIL import Image

PATCH = 28           # pixels per LLM token side (14 px patch * 2x2 merge)
MIN_TOKENS = 4       # Qwen2.5-VL min_pixels = 56*56 -> 2x2 tokens


def round28(v):
    return max(PATCH, int(round(v / PATCH)) * PATCH)


def native_dims(w, h, scale=1.0):
    """Dims (multiples of 28) used for a full-quality frame of size (w, h)."""
    return round28(w * scale), round28(h * scale)


def tokens_for(w, h):
    return (w // PATCH) * (h // PATCH)


def dims_for_tokens(w, h, max_tokens):
    """Largest aspect-preserving (W, H), multiples of 28, with tokens <= max_tokens
    and W <= w, H <= h. Returns None if even the smallest image does not fit."""
    if max_tokens < MIN_TOKENS:
        return None
    gw, gh = w // PATCH, h // PATCH
    if gw * gh <= max_tokens:
        return gw * PATCH, gh * PATCH
    s = math.sqrt(max_tokens / (gw * gh))
    best = None
    # search around the continuous solution; grids are small so this is cheap
    for cw in range(2, gw + 1):
        ideal = cw * gh / gw
        ch = min(gh, max_tokens // cw, int(math.floor(ideal + 1)))
        if ch < 2 or ch < ideal - 1:       # keep the aspect ratio within one token row
            continue
        if best is None or cw * ch > best[0] * best[1]:
            best = (cw, ch)
    if best is None:
        return None
    return best[0] * PATCH, best[1] * PATCH


def resize(img, w, h):
    if img.size == (w, h):
        return img
    return img.resize((w, h), Image.BICUBIC)


def crop_box_for_tokens(frame_w, frame_h, center, max_tokens):
    """A crop (x0, y0, x1, y1), sides multiples of 28, same aspect ratio as the frame,
    centred on `center` (clamped to the frame), with <= max_tokens tokens at native
    resolution. Returns None if max_tokens is below the minimum image size."""
    dims = dims_for_tokens(frame_w, frame_h, max_tokens)
    if dims is None:
        return None
    cw, ch = dims
    cx, cy = center
    x0 = int(round(min(max(cx - cw / 2, 0), frame_w - cw)))
    y0 = int(round(min(max(cy - ch / 2, 0), frame_h - ch)))
    return x0, y0, x0 + cw, y0 + ch


def block_diff(img_a, img_b):
    """Mean absolute difference (0-255) per 28x28 block between two same-size images.
    Returns an array of shape (h/28, w/28) in row-major token order."""
    a = np.asarray(img_a.convert("L"), dtype=np.float32)
    b = np.asarray(img_b.convert("L"), dtype=np.float32)
    assert a.shape == b.shape, (a.shape, b.shape)
    gh, gw = a.shape[0] // PATCH, a.shape[1] // PATCH
    d = np.abs(a - b)[: gh * PATCH, : gw * PATCH]
    return d.reshape(gh, PATCH, gw, PATCH).mean(axis=(1, 3))
