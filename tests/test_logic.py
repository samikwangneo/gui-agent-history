"""Fast tests that need no model or data: python -m pytest tests/test_logic.py -q"""
import numpy as np
import pytest
from PIL import Image

from gah import imaging, metrics
from gah.history import HistoryBuilder, all_configs, parse_config, _waterfill
from gah.prompt import build_content, parse_action

FW, FH = imaging.native_dims(1280, 720)


def test_native_dims_and_tokens():
    assert (FW, FH) == (1288, 728)
    assert imaging.tokens_for(FW, FH) == 46 * 26


@pytest.mark.parametrize("budget", [4, 10, 50, 119, 300, 600, 1196, 5000])
def test_dims_for_tokens_respects_budget(budget):
    d = imaging.dims_for_tokens(FW, FH, budget)
    assert d is not None
    w, h = d
    assert w % 28 == 0 and h % 28 == 0
    assert imaging.tokens_for(w, h) <= budget
    assert w <= FW and h <= FH
    if budget >= 50:  # aspect ratio roughly kept
        assert abs((w / h) - (FW / FH)) / (FW / FH) < 0.25


def test_dims_for_tokens_too_small():
    assert imaging.dims_for_tokens(FW, FH, 3) is None


def test_crop_box():
    box = imaging.crop_box_for_tokens(FW, FH, (1280, 700), 100)
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= FW and 0 <= y0 < y1 <= FH
    assert imaging.tokens_for(x1 - x0, y1 - y0) <= 100


def test_waterfill():
    a = _waterfill(1000, [1, 0.5, 0.25], 500)
    assert sum(a) <= 1000 and max(a) <= 500 and a[0] >= a[1] >= a[2]
    assert _waterfill(10**6, [1, 1], 7) == [7, 7]


def _steps(n):
    return [{"step_idx": i, "action_repr": f"[link] item {i} -> CLICK", "op": "CLICK", "value": "",
             "gold_boxes": [[100 + 10 * i, 100, 50, 20]], "task": "do something",
             "crop_top": 0.0} for i in range(n)]


def _builder(n):
    rng = np.random.default_rng(0)
    frames = [Image.fromarray(rng.integers(0, 255, (FH, FW, 3), dtype=np.uint8)) for _ in range(n)]
    # make frame 1 identical to frame 2 except a small patch -> diff keeps few tokens
    a = np.asarray(frames[2]).copy()
    a[:56, :56] = 0
    frames[1] = Image.fromarray(a)
    summ = {i: " ".join(f"word{j}" for j in range(80)) for i in range(n)}
    return HistoryBuilder((FW, FH), window=4, load_base=lambda p: frames[p], get_summary=lambda p: summ[p],
                          count_tokens=lambda s: len(s.split()),
                          truncate=lambda s, k: " ".join(s.split()[:max(0, k)]))


@pytest.mark.parametrize("config", all_configs())
@pytest.mark.parametrize("t", [0, 1, 3, 6])
def test_every_config_within_budget(config, t):
    steps = _steps(8)
    b = _builder(8)
    plan = b.build(steps, t, config)
    m, B = parse_config(config)
    n = min(t, 4)
    assert plan.n_past == n
    if m in ("none", "actions"):
        assert plan.history_tokens == 0
    elif n > 0:
        assert plan.history_tokens <= (B or 100) / 100 * n * b.F + 1e-9
    content = build_content("task", steps, t, plan, (FW, FH))
    n_img = sum(1 for c in content if c["type"] == "image")
    assert n_img == 1 + sum(1 for e in plan.entries if e.kind == "image")
    assert content[-1]["type"] == "text" and "JSON" in content[-1]["text"]
    if m == "none":
        assert "Previous actions" not in content[0]["text"]


def test_full_equals_100_budgets():
    steps, b = _steps(6), _builder(6)
    full = b.build(steps, 5, "full")
    for m in ("lastk", "downscale", "crop"):
        p = b.build(steps, 5, f"{m}@100")
        assert [e.image.signature() for e in p.entries] == [e.image.signature() for e in full.entries]


def test_lastk_and_downscale_shapes():
    steps, b = _steps(6), _builder(6)
    p = b.build(steps, 5, "lastk@50")       # n=4 -> k=2
    assert [e.kind for e in p.entries] == ["omitted", "omitted", "image", "image"]
    p = b.build(steps, 5, "downscale@25")
    toks = [e.tokens for e in p.entries]
    assert toks == sorted(toks), toks       # older frames get fewer tokens


def test_diff_keeps_changed_blocks_only():
    steps, b = _steps(4), _builder(4)
    p = b.build(steps, 3, "diff@100")
    e1 = [e for e in p.entries if e.step_idx == 1][0]
    assert e1.kind == "image" and e1.tokens == 4      # only the 56x56 corner (2x2 tokens) changed
    assert e1.image.keep[:2, :2].all() and e1.image.keep.sum() == 4


def test_hybrid_mixes():
    steps, b = _steps(8), _builder(8)
    p = b.build(steps, 6, "hybrid@50")
    kinds = [e.kind for e in p.entries]
    assert kinds[:2] == ["summary", "summary"] and kinds[2:] == ["image", "image"]


@pytest.mark.parametrize("text,op,pt,val", [
    ('{"action": "CLICK", "point": [120, 45], "value": ""}', "CLICK", (120, 45), ""),
    ('```json\n{"action": "TYPE", "point": [10.5, 20], "value": "new york"}\n```', "TYPE", (10.5, 20), "new york"),
    ("{'action': 'SELECT', 'point_2d': [5, 6], 'value': 'Price'}", "SELECT", (5, 6), "Price"),
    ('{"action": "CLICK", "bbox_2d": [0, 0, 100, 50]}', "CLICK", (50, 25), ""),
    ("CLICK (300, 400)", "CLICK", (300, 400), ""),
])
def test_parse_action(text, op, pt, val):
    a = parse_action(text)
    assert a["ok"] and a["op"] == op and a["point"] == pt and a["value"] == val


def test_parse_garbage():
    assert not parse_action("I am not sure")["ok"]


def test_metrics():
    step = {"op": "TYPE", "value": "New York", "gold_boxes": [[100, 100, 50, 20]], "step_idx": 0}
    s = metrics.score(step, (120, 110), "TYPE", "new york")
    assert s == {"elem_acc": 1.0, "op_f1": 1.0, "op_acc": 1.0, "step_sr": 1.0}
    s = metrics.score(step, (120, 110), "TYPE", "new")
    assert s["elem_acc"] == 1.0 and 0 < s["op_f1"] < 1 and s["step_sr"] == 0.0
    s = metrics.score(step, (10, 10), "TYPE", "new york")
    assert s["elem_acc"] == 0.0 and s["step_sr"] == 0.0
    click = {"op": "CLICK", "value": "", "gold_boxes": [[0, 0, 10, 10]], "step_idx": 0}
    assert metrics.score(click, (5, 5), "CLICK", "")["step_sr"] == 1.0
