"""Step-level Mind2Web metrics for screenshot-only agents (SeeClick-style).

element_acc : predicted click point lies inside a gold target box
op_f1       : token-level F1 between "OP value" strings (Mind2Web operation F1)
step_sr     : element correct AND op matches AND value matches (op_f1 == 1)
"""
import re
from collections import Counter


def _tokens(s):
    return re.findall(r"\w+", (s or "").lower())


def token_f1(pred, gold):
    p, g = _tokens(pred), _tokens(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def op_string(op, value):
    op = (op or "").upper()
    return op if op == "CLICK" else f"{op} {value or ''}".strip()


def in_box(pt, box, pad=0.0):
    x, y = pt
    bx, by, bw, bh = box
    return bx - pad <= x <= bx + bw + pad and by - pad <= y <= by + bh + pad


def score(step, pred_point_frame, pred_op, pred_value):
    """pred_point_frame: (x, y) in 1280x720 frame coordinates, or None."""
    elem = bool(pred_point_frame is not None and any(in_box(pred_point_frame, b) for b in step["gold_boxes"]))
    gold_s = op_string(step["op"], step["value"])
    pred_s = op_string(pred_op, pred_value)
    f1 = token_f1(pred_s, gold_s)
    op_ok = (pred_op or "").upper() == step["op"]
    return {"elem_acc": float(elem), "op_f1": f1, "op_acc": float(op_ok),
            "step_sr": float(elem and op_ok and f1 == 1.0)}


def error_type(step, steps, pred_point_frame, pred_op, pred_value, parsed_ok, s):
    """Automatic error category (manual labels refine these in the error analysis).
    correct | parse_fail | repeat_prev | skip_ahead | wrong_op | wrong_value | wrong_element"""
    if s["step_sr"] == 1.0:
        return "correct"
    if not parsed_ok:
        return "parse_fail"
    t = step["step_idx"]
    pv = " ".join(_tokens(pred_value))
    # typed/selected a value that belongs to an earlier step -> repeating history
    if pred_op in ("TYPE", "SELECT") and pv:
        for p in range(t):
            if steps[p]["op"] in ("TYPE", "SELECT") and " ".join(_tokens(steps[p]["value"])) == pv:
                if " ".join(_tokens(step["value"])) != pv:
                    return "repeat_prev"
        for q in range(t + 1, len(steps)):
            if steps[q]["op"] in ("TYPE", "SELECT") and " ".join(_tokens(steps[q]["value"])) == pv:
                return "skip_ahead"
    # clicked where the previous action's element was (frames are usually the same page)
    if pred_point_frame is not None and t > 0 and s["elem_acc"] == 0.0:
        prev = steps[t - 1]
        if prev.get("crop_top") == step.get("crop_top") and prev["gold_boxes"] and \
                any(in_box(pred_point_frame, b) for b in prev["gold_boxes"]):
            return "repeat_prev"
    if s["elem_acc"] == 0.0:
        return "wrong_element"
    if (pred_op or "") != step["op"]:
        return "wrong_op"
    return "wrong_value"
