"""Draw gold boxes (green) and, optionally, predictions (red) on frames for checking.

    python -m gah.viz --n 6                         # random prepared steps -> results/viz/
    python -m gah.viz --preds results/main --config full --n 20 --errors-only
"""
import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from .paths import M2W_DIR, RESULTS_DIR, SPLITS


def draw(step, pred=None):
    im = Image.open(M2W_DIR / step["frame"]).convert("RGB")
    d = ImageDraw.Draw(im)
    for x, y, w, h in step["gold_boxes"]:
        d.rectangle([x, y, x + w, y + h], outline=(0, 200, 0), width=4)
    if pred and pred.get("pred_point"):
        px, py = pred["pred_point"]
        d.ellipse([px - 9, py - 9, px + 9, py + 9], outline=(230, 0, 0), width=4)
        d.line([px - 14, py, px + 14, py], fill=(230, 0, 0), width=2)
        d.line([px, py - 14, px, py + 14], fill=(230, 0, 0), width=2)
    label = f"{step['op']} {step['value']} | {step['action_repr'][:90]}"
    if pred:
        label += f"\npred: {pred.get('pred_op')} {pred.get('pred_value', '')} ({pred.get('error_type')})"
    d.rectangle([0, 0, im.width, 44 if pred else 24], fill=(255, 255, 255))
    d.text((6, 4), label, fill=(0, 0, 0))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preds", default=None, help="results run dir")
    ap.add_argument("--config", default="full")
    ap.add_argument("--errors-only", action="store_true")
    ap.add_argument("--out", default=str(RESULTS_DIR / "viz"))
    args = ap.parse_args()
    steps = {}
    for sp in SPLITS:
        p = M2W_DIR / sp / "steps.jsonl"
        if p.exists():
            for line in open(p, encoding="utf-8"):
                s = json.loads(line)
                steps[s["action_uid"]] = s
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    if args.preds:
        preds = []
        for f in Path(args.preds).glob("preds_*.jsonl"):
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                if r.get("config") == args.config and "step_sr" in r and (not args.errors_only or r["step_sr"] == 0):
                    preds.append(r)
        rng.shuffle(preds)
        for r in preds[: args.n]:
            draw(steps[r["action_uid"]], r).save(out / f"{args.config}_{r['action_uid'][:8]}.jpg")
    else:
        uids = sorted(u for u, s in steps.items() if s["is_eval"])
        rng.shuffle(uids)
        for u in uids[: args.n]:
            draw(steps[u]).save(out / f"gold_{u[:8]}.jpg")
    print(f"wrote images to {out}")


if __name__ == "__main__":
    main()
