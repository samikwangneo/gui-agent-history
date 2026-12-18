"""Prompt construction and action parsing."""
import json
import re

SYSTEM = ("You are a web browsing agent. You look at screenshots of a web browser and choose "
          "the next action that moves the user's task forward.")

INSTRUCTION = (
    "What is the next action?\n"
    "- CLICK: click a link, button, tab, checkbox, menu item, filter option or any other element.\n"
    "- TYPE: type text into a text field or search box.\n"
    "- SELECT: pick an option in a drop-down <select> form field (only for real drop-down fields; "
    "use CLICK for everything else).\n"
    "Answer with only one JSON object on one line, for example:\n"
    '{{"action": "CLICK", "point": [x, y], "value": ""}}\n'
    "where point is the pixel coordinate of the target element in the current screen "
    "({w}x{h} pixels) and value is the text to type or the option to select (empty for CLICK)."
)

SUMMARY_PROMPT = (
    "This is a screenshot of a web browser while a user works on the task: \"{task}\".\n"
    "Write a short description of this screen so the user can remember it later without the image. "
    "Put the most important information first: which website and page this is, what is open or "
    "selected, the values already entered in forms, filters or options that are set, and the main "
    "content relevant to the task. Use plain sentences, at most 120 words."
)


def clean_repr(r):
    return " ".join(r.split())


def build_content(task, steps, t, plan, current_dims):
    """Return a list of content items: {"type": "text", "text": ...} or
    {"type": "image", "spec": ImageSpec | "current"}. Images appear in order."""
    items = []
    add = lambda s: items.append({"type": "text", "text": s})
    add(f"Task: {task}\n")
    if plan.show_actions:
        if t == 0:
            add("Previous actions: none (this is the first step).\n")
        else:
            lines = "\n".join(f"{i + 1}. {clean_repr(steps[i]['action_repr'])}" for i in range(t))
            add(f"Previous actions:\n{lines}\n")
    shown = [e for e in plan.entries if e.kind != "omitted"]
    if shown:
        add("\nScreens from previous steps (oldest first). These are only context: the action "
            "shown with each screen has ALREADY been done.\n")
        for e in shown:
            done = clean_repr(steps[e.step_idx]["action_repr"])
            head = f"Screen before action {e.step_idx + 1} (already done: {done})"
            if e.kind == "summary":
                add(f"{head} (text summary): {e.text}\n")
            else:
                note = f" ({e.note})" if e.note else ""
                add(f"{head}{note}:")
                items.append({"type": "image", "spec": e.image})
                add("\n")
    w, h = current_dims
    add("\nCurrent screen (act on this one):")
    items.append({"type": "image", "spec": "current"})
    extra = ""
    if shown:
        extra = ("Do not repeat an action that is already done. The point must be on the CURRENT "
                 "screen (the last image), not on a previous screen.\n")
    add("\n" + extra + INSTRUCTION.format(w=w, h=h))
    # merge adjacent text items
    merged = []
    for it in items:
        if it["type"] == "text" and merged and merged[-1]["type"] == "text":
            merged[-1]["text"] += it["text"]
        else:
            merged.append(dict(it))
    return merged


_NUM = r"-?\d+(?:\.\d+)?"


def parse_action(text):
    """Parse the model output into {"op", "point": (x, y) | None, "value", "ok"}.
    Coordinates are in the pixel space of the current screen as given to the model."""
    out = {"op": None, "point": None, "value": "", "ok": False}
    if not text:
        return out
    s = text.strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    obj = None
    for m in re.finditer(r"\{.*?\}", s, flags=re.S):
        frag = m.group(0)
        # allow a nested list inside (point) by expanding to the matching brace
        try:
            obj = json.loads(frag)
            break
        except json.JSONDecodeError:
            try:
                obj = json.loads(frag.replace("'", '"'))
                break
            except json.JSONDecodeError:
                continue
    if isinstance(obj, list) and obj:
        obj = obj[0]
    if isinstance(obj, dict):
        low = {str(k).lower(): v for k, v in obj.items()}
        op = low.get("action") or low.get("action_type") or low.get("op") or low.get("type")
        if isinstance(op, str):
            out["op"] = op.strip().upper()
        pt = None
        for key in ("point", "point_2d", "coordinate", "coordinates", "click", "position", "xy"):
            if key in low:
                pt = low[key]
                break
        if pt is None and "bbox_2d" in low:
            b = low["bbox_2d"]
            if isinstance(b, (list, tuple)) and len(b) == 4:
                pt = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
        if pt is None and "x" in low and "y" in low:
            pt = [low["x"], low["y"]]
        if isinstance(pt, str):
            nums = re.findall(_NUM, pt)
            pt = [float(v) for v in nums[:2]] if len(nums) >= 2 else None
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            try:
                out["point"] = (float(pt[0]), float(pt[1]))
            except (TypeError, ValueError):
                pass
        val = low.get("value", low.get("text", ""))
        out["value"] = "" if val is None else str(val)
    else:
        m = re.search(r"\b(CLICK|TYPE|SELECT)\b", s, flags=re.I)
        if m:
            out["op"] = m.group(1).upper()
        m = re.search(rf"\(?\[?\s*({_NUM})\s*,\s*({_NUM})\s*\]?\)?", s)
        if m:
            out["point"] = (float(m.group(1)), float(m.group(2)))
    if out["op"] not in ("CLICK", "TYPE", "SELECT"):
        out["op"] = {"INPUT": "TYPE", "ENTER": "TYPE", "TAP": "CLICK", "PRESS": "CLICK",
                     "CHOOSE": "SELECT"}.get(out["op"] or "", out["op"])
    out["ok"] = out["op"] in ("CLICK", "TYPE", "SELECT") and out["point"] is not None
    return out
