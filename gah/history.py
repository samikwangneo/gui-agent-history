"""History representations at a matched token budget.

For step t of a task the agent may see the last W past steps (window, default 4).
"Full history" = those past screenshots at full resolution, which costs
T_full = n_past * F tokens (F = tokens of one full frame). A method run at budget B%
may spend at most floor(B/100 * T_full) history tokens, counting visual tokens that
reach the LLM plus summary text tokens. Past *actions* (as text) are given to every
method except `none`, and are not counted in the budget because they are identical
across methods.

Methods (config names):
    none                no actions, no screens
    actions             past actions only
    full                last W screens at full resolution (= 100% budget)
    lastk@B             the k most recent full screens, k = floor(B% * n_past)
    downscale@B         every screen kept, older ones smaller (token share ~ 0.5^(age-1))
    crop@B              native-resolution crop around each past step's target element
    diff@B              only 28x28 blocks that changed before the next screen
                        (tokens dropped after the vision encoder, positions kept)
    summary@B           a text summary per past screen, truncated to the budget
    hybrid@B            summaries for screens of age >= 3, downscaled pixels for the 2 most recent
"""
import hashlib
import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from . import imaging

WINDOW = 4
DOWNSCALE_DECAY = 0.5
DIFF_THRESHOLD = 3.0      # mean abs grayscale difference (0-255) for a 28x28 block to count as changed
HYBRID_RECENT = 2

BUDGETS = (10, 25, 50, 100)
BUDGETED_METHODS = ("lastk", "downscale", "crop", "diff", "summary", "hybrid")


def all_configs():
    cfgs = ["none", "actions", "full"]
    for m in BUDGETED_METHODS:
        for b in BUDGETS:
            cfgs.append(f"{m}@{b}")
    return cfgs


def parse_config(name):
    if "@" in name:
        m, b = name.split("@")
        return m, int(b)
    return name, None


@dataclass
class ImageSpec:
    step_idx: int                 # which step's frame
    width: int                    # size of the image given to the processor (multiples of 28)
    height: int
    crop: Optional[tuple] = None  # (x0, y0, x1, y1) in base-frame pixels, cut before resizing
    keep: Optional[np.ndarray] = None   # bool (h/28, w/28) mask of tokens to keep (diff)

    @property
    def tokens(self):
        if self.keep is not None:
            return int(self.keep.sum())
        return imaging.tokens_for(self.width, self.height)

    def signature(self):
        k = None if self.keep is None else hashlib.md5(np.packbits(self.keep).tobytes()).hexdigest()
        return ("img", self.step_idx, self.width, self.height, self.crop, k)


@dataclass
class PastEntry:
    step_idx: int
    kind: str                     # image | summary | omitted
    image: Optional[ImageSpec] = None
    text: str = ""
    tokens: int = 0
    note: str = ""                # e.g. "downscaled", "crop around target", "changed regions only"


@dataclass
class HistoryPlan:
    config: str
    show_actions: bool
    entries: list = field(default_factory=list)
    n_past: int = 0
    full_tokens: int = 0          # T_full for this step
    budget_tokens: Optional[int] = None

    @property
    def history_tokens(self):
        return sum(e.tokens for e in self.entries)


def _waterfill(total, weights, cap):
    """Split `total` tokens across items proportionally to `weights`, each <= cap."""
    alloc = [0.0] * len(weights)
    active = list(range(len(weights)))
    remaining = float(total)
    while active and remaining > 1e-9:
        wsum = sum(weights[i] for i in active)
        capped = []
        for i in active:
            share = remaining * weights[i] / wsum
            if alloc[i] + share >= cap:
                capped.append(i)
        if not capped:
            for i in active:
                alloc[i] += remaining * weights[i] / wsum
            remaining = 0
            break
        for i in capped:
            remaining -= cap - alloc[i]
            alloc[i] = cap
            active.remove(i)
    return [int(math.floor(a + 1e-9)) for a in alloc]


class HistoryBuilder:
    """Builds a HistoryPlan for (task steps, t, config).

    frame_dims: (w, h) of the base frame given to the model (multiples of 28).
    load_base(step_idx) -> PIL image at frame_dims (only needed by diff).
    get_summary(step_idx) -> summary text (only needed by summary/hybrid).
    count_tokens(text) -> int; truncate(text, n) -> text with <= n tokens.
    """

    def __init__(self, frame_dims, window=WINDOW, load_base: Callable = None,
                 get_summary: Callable = None, count_tokens: Callable = None,
                 truncate: Callable = None, diff_threshold=DIFF_THRESHOLD):
        self.fw, self.fh = frame_dims
        self.F = imaging.tokens_for(self.fw, self.fh)
        self.window = window
        self.load_base = load_base
        self.get_summary = get_summary
        self.count_tokens = count_tokens
        self.truncate = truncate
        self.diff_threshold = diff_threshold

    # ---- helpers -------------------------------------------------------------------
    def _full(self, p):
        return PastEntry(p, "image", ImageSpec(p, self.fw, self.fh), tokens=self.F)

    def _downscaled(self, p, allowance):
        dims = imaging.dims_for_tokens(self.fw, self.fh, allowance)
        if dims is None:
            return PastEntry(p, "omitted", note="over budget")
        w, h = dims
        note = "" if (w, h) == (self.fw, self.fh) else "downscaled"
        return PastEntry(p, "image", ImageSpec(p, w, h), tokens=imaging.tokens_for(w, h), note=note)

    def _summary(self, p, cap):
        text = self.get_summary(p)
        text = self.truncate(text, cap)
        n = self.count_tokens(text) if text else 0
        if n == 0:
            return PastEntry(p, "omitted", note="over budget")
        return PastEntry(p, "summary", text=text, tokens=n)

    def _target_center(self, step):
        boxes = step.get("gold_boxes") or []
        sx, sy = self.fw / 1280.0, self.fh / 720.0
        if boxes:
            x, y, w, h = boxes[0]
            return ((x + w / 2) * sx, (y + h / 2) * sy)
        return (self.fw / 2, self.fh / 2)

    def _diff(self, p, allowance, ref_idx):
        a = self.load_base(p)
        b = self.load_base(ref_idx)
        d = imaging.block_diff(a, b)
        changed = d > self.diff_threshold
        n_keep = min(int(changed.sum()), allowance)
        if n_keep <= 0:
            return PastEntry(p, "omitted", note="no visible change")
        if n_keep == d.size:
            return PastEntry(p, "image", ImageSpec(p, self.fw, self.fh), tokens=self.F)
        order = np.argsort(-d, axis=None, kind="stable")[:n_keep]
        keep = np.zeros(d.size, dtype=bool)
        keep[order] = True
        keep = keep.reshape(d.shape)
        spec = ImageSpec(p, self.fw, self.fh, keep=keep)
        return PastEntry(p, "image", spec, tokens=spec.tokens, note="changed regions only")

    # ---- main ----------------------------------------------------------------------
    def build(self, steps, t, config):
        method, B = parse_config(config)
        past = list(range(max(0, t - self.window), t))
        n = len(past)
        plan = HistoryPlan(config, show_actions=(method != "none"), n_past=n, full_tokens=n * self.F)
        if method in ("none", "actions") or n == 0:
            return plan
        if method == "full" or (B == 100 and method in ("lastk", "downscale", "crop")):
            plan.entries = [self._full(p) for p in past]
            plan.budget_tokens = plan.full_tokens
            return plan

        T = int(math.floor(B / 100.0 * plan.full_tokens + 1e-9))
        plan.budget_tokens = T
        per_frame = T // n
        ages = [t - p for p in past]   # oldest first; age 1 = most recent

        if method == "lastk":
            k = int(math.floor(B / 100.0 * n + 1e-9))
            plan.entries = [self._full(p) if t - p <= k else PastEntry(p, "omitted", note="not in last k")
                            for p in past]
        elif method == "downscale":
            alloc = _waterfill(T, [DOWNSCALE_DECAY ** (a - 1) for a in ages], self.F)
            plan.entries = [self._downscaled(p, al) for p, al in zip(past, alloc)]
        elif method == "crop":
            entries = []
            for p in past:
                box = imaging.crop_box_for_tokens(self.fw, self.fh, self._target_center(steps[p]),
                                                  min(per_frame, self.F))
                if box is None:
                    entries.append(PastEntry(p, "omitted", note="over budget"))
                    continue
                w, h = box[2] - box[0], box[3] - box[1]
                full = (w, h) == (self.fw, self.fh)
                spec = ImageSpec(p, w, h, crop=None if full else box)
                entries.append(PastEntry(p, "image", spec, tokens=spec.tokens,
                                         note="" if full else "crop around the element acted on"))
            plan.entries = entries
        elif method == "diff":
            # reference for screen p is the next screen (p+1), which the model also sees
            # (either as history or as the current screen)
            plan.entries = [self._diff(p, min(per_frame, self.F), p + 1) for p in past]
        elif method == "summary":
            plan.entries = [self._summary(p, min(per_frame, self.F)) for p in past]
        elif method == "hybrid":
            old = [p for p in past if t - p > HYBRID_RECENT]
            recent = [p for p in past if t - p <= HYBRID_RECENT]
            old_entries = {p: self._summary(p, min(per_frame, self.F)) for p in old}
            remaining = T - sum(e.tokens for e in old_entries.values())
            alloc = _waterfill(max(0, remaining), [DOWNSCALE_DECAY ** (t - p - 1) for p in recent], self.F)
            rec_entries = {p: self._downscaled(p, al) for p, al in zip(recent, alloc)}
            plan.entries = [old_entries.get(p) or rec_entries[p] for p in past]
        else:
            raise ValueError(f"unknown method {method}")
        assert plan.history_tokens <= T, (config, plan.history_tokens, T)
        return plan
