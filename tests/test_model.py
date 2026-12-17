"""Model tests (need the downloaded model; slow on CPU, a few seconds on GPU).
    python -m pytest tests/test_model.py -q -s
"""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from gah import imaging
from gah.paths import MODEL_DIR

pytestmark = pytest.mark.skipif(not (MODEL_DIR / "config.json").exists(), reason="model not downloaded")


@pytest.fixture(scope="module")
def runner():
    from gah.model import QwenRunner
    return QwenRunner(MODEL_DIR)


def _img(w, h, text, color):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([w // 4, h // 3, w // 2, h // 2], fill=color)
    d.text((10, 10), text, fill="black")
    return im


def _content(n_hist):
    c = [{"type": "text", "text": "Task: find the blue button.\nScreens from previous steps:\n"}]
    for i in range(n_hist):
        c += [{"type": "text", "text": f"Screen {i}:"}, {"type": "image"}]
    c += [{"type": "text", "text": "\nCurrent screen:"}, {"type": "image"},
          {"type": "text", "text": '\nAnswer with JSON {"action": "CLICK", "point": [x, y], "value": ""}.'}]
    return c


def test_custom_decode_matches_reference_forward(runner):
    """Greedy tokens from our KV-cached decoder == argmax of a cache-free stock HF forward."""
    imgs = [_img(336, 196, "old page", "red"), _img(336, 196, "current page", "blue")]
    c = _content(1)
    ours = runner.generate(c, imgs, max_new_tokens=24)
    ids = ours["token_ids"]
    ref = runner.reference_logits(c, imgs, ids)
    print("\nours:", ours["text"])
    assert ids, "generated nothing"
    ref = ref[: len(ids)].float()
    if runner.dtype.is_floating_point and runner.dtype.itemsize >= 4:      # fp32 (CPU): exact
        assert ref.argmax(-1).tolist() == ids
    else:  # bf16 (GPU): cached vs cache-free kernels round differently; allow near-ties only
        chosen = ref[range(len(ids)), ids]
        gap = (ref.max(-1).values - chosen)
        print("max logit gap of chosen tokens (bf16):", float(gap.max()))
        assert float(gap.max()) < 1.0
    assert ours["image_tokens_kept"] == ours["image_tokens_total"] == 2 * (336 // 28) * (196 // 28)


def test_token_drop_reduces_prompt(runner):
    imgs = [_img(336, 196, "old page", "red"), _img(336, 196, "current page", "blue")]
    keep = np.zeros((196 // 28, 336 // 28), dtype=bool)
    keep[2:4, 3:6] = True
    out = runner.generate(_content(1), imgs, keep_masks=[keep, None], max_new_tokens=24)
    full = runner.generate(_content(1), imgs, max_new_tokens=24)
    n = (336 // 28) * (196 // 28)
    assert out["prompt_tokens"] == full["prompt_tokens"] - (n - keep.sum())
    assert out["image_tokens_kept"] == n + keep.sum()
    print("\ndropped-token output:", out["text"])


def test_drop_all_but_equivalent_when_keep_all(runner):
    imgs = [_img(336, 196, "old page", "red"), _img(336, 196, "current page", "blue")]
    keep = np.ones((196 // 28, 336 // 28), dtype=bool)
    a = runner.generate(_content(1), imgs, keep_masks=[keep, None], max_new_tokens=16)
    b = runner.generate(_content(1), imgs, max_new_tokens=16)
    assert a["text"] == b["text"]


def test_truncate(runner):
    s = "The page shows a search form with origin New York and destination Boston, and a date picker."
    for n in (0, 3, 8, 100):
        t = runner.truncate(s, n)
        assert runner.count_tokens(t) <= n
        assert s.startswith(t)
