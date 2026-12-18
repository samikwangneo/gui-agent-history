"""Download a few Multimodal-Mind2Web test shards and turn them into evaluation steps.

For every step we save one 1280x720 "viewport" crop of the full-page screenshot that
contains the target element (screenshots in the dataset are whole pages, up to ~58k px
tall). The crop is chosen automatically and deterministically:
  * if the target is in the first screen of the page, the crop is the top of the page;
  * otherwise the page is "scrolled" so that the target sits at a random (seeded by
    action_uid) height inside the window, so the target is not always centred.
Pages that are not 1280 px wide are rescaled to 1280 px width first.

Only complete tasks (all steps present in the downloaded shards) are kept, then tasks
are sampled with a fixed seed until each split has >= --target-steps evaluable steps.
Steps whose target element is missing from the page (~10% in Mind2Web), or whose target
box is blank in the screenshot (e.g. an open dropdown menu the screenshot did not capture),
are kept as history but marked is_eval=False and not scored.

Usage (login node: needs internet):
    python -m gah.prep_mind2web --download
    python -m gah.prep_mind2web --process          # CPU only, ~5-10 min
or both at once:  python -m gah.prep_mind2web --download --process
"""
import argparse
import hashlib
import io
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from .paths import M2W_DIR, RAW_DIR, SPLITS

Image.MAX_IMAGE_PIXELS = None  # full-page screenshots are huge but trusted dataset images

REPO = "osunlp/Multimodal-Mind2Web"
FRAME_W, FRAME_H = 1280, 720
# Two shards per split, spread out across the split (tasks are grouped by website in the files).
DEFAULT_SHARDS = {
    "test_task": [0, 3],
    "test_website": [0, 2],
    "test_domain": [2, 7],
}
BLANK_STD = 2.0   # target box with grayscale std below this is "not visible" (e.g. unrendered menu)
COLUMNS = ["action_uid", "annotation_id", "confirmed_task", "website", "domain", "subdomain",
           "operation", "pos_candidates", "action_reprs", "target_action_index",
           "target_action_reprs", "screenshot"]


def list_shard_files(split):
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    files = sorted(f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
    if not files:
        sys.exit(f"No parquet files found for split {split} in {REPO}")
    return files


def download(splits, shards):
    from huggingface_hub import HfApi, hf_hub_download
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    sha = HfApi().dataset_info(REPO).sha
    for split in splits:
        files = list_shard_files(split)
        for i in shards[split]:
            fn = files[i]
            if (RAW_DIR / fn).exists():
                print(f"[download] have {fn}")
                continue
            print(f"[download] {fn} ...", flush=True)
            hf_hub_download(REPO, fn, repo_type="dataset", revision=sha, local_dir=RAW_DIR)
    (RAW_DIR / "REVISION").write_text(sha)
    print(f"[download] done. dataset revision {sha}")


def parse_bbox(cand_json):
    c = json.loads(cand_json)
    attrs = json.loads(c["attributes"])
    x, y, w, h = (float(v) for v in attrs["bounding_box_rect"].split(","))
    return {"bbox": [x, y, w, h], "original": bool(c.get("is_original_target", False))}


def seeded_uniform(key, lo, hi):
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return lo + (hi - lo) * h


def choose_window(page_h, target, uid):
    """Return the top y (in 1280-wide page coords) of a FRAME_H-tall window."""
    if page_h <= FRAME_H or target is None:
        return 0.0
    x, y, w, h = target
    if y + h <= FRAME_H:            # visible without scrolling
        return 0.0
    cy = y + h / 2
    top = cy - seeded_uniform(uid, 0.25, 0.75) * FRAME_H
    if h <= FRAME_H:                # make sure the whole target is inside
        top = min(max(top, y + h - FRAME_H), y)
    return float(min(max(top, 0.0), page_h - FRAME_H))


def make_frame(img_bytes, target, uid):
    """Crop a FRAME_W x FRAME_H viewport from a full-page screenshot.
    Returns (frame PIL image, scale, top) where page coords -> frame coords is
    (x*scale, y*scale - top)."""
    im = Image.open(io.BytesIO(img_bytes))
    W0, H0 = im.size
    s = FRAME_W / W0
    page_h = H0 * s
    tgt = None if target is None else [v * s for v in target]
    top = choose_window(page_h, tgt, uid)
    # crop in original pixel space, then resize to FRAME_W x FRAME_H
    box = (0, int(round(top / s)), W0, int(round((top + FRAME_H) / s)))
    crop = im.crop(box).convert("RGB")   # PIL pads with black if the page is shorter
    if crop.size != (FRAME_W, FRAME_H):
        crop = crop.resize((FRAME_W, FRAME_H), Image.BICUBIC)
    if page_h < FRAME_H:   # short page: paint the padding white instead of black
        canvas = Image.new("RGB", (FRAME_W, FRAME_H), "white")
        canvas.paste(im.convert("RGB").resize((FRAME_W, max(1, int(round(page_h))))), (0, 0))
        crop = canvas
    return crop, s, top


def to_frame_coords(bbox, s, top):
    x, y, w, h = bbox
    x0, y0, x1, y1 = x * s, y * s - top, (x + w) * s, (y + h) * s - top
    # clip to frame
    x0c, y0c = max(0.0, x0), max(0.0, y0)
    x1c, y1c = min(float(FRAME_W), x1), min(float(FRAME_H), y1)
    if x1c - x0c < 1 or y1c - y0c < 1:
        return None
    return [round(x0c, 1), round(y0c, 1), round(x1c - x0c, 1), round(y1c - y0c, 1)]


def target_visible(frame, box):
    x, y, w, h = box
    a = np.asarray(frame.convert("L"), dtype=np.float32)[int(y):int(y + h) + 1, int(x):int(x + w) + 1]
    return a.size > 0 and float(a.std()) >= BLANK_STD


def load_rows(split):
    files = sorted((RAW_DIR / "data").glob(f"{split}-*.parquet"))
    if not files:
        sys.exit(f"No downloaded shards for {split} in {RAW_DIR/'data'}. Run with --download first.")
    rows = []
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g, columns=COLUMNS).to_pylist():
                r["_file"] = f.name
                rows.append(r)
    return rows


def process_split(split, target_steps, seed):
    rows = load_rows(split)
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["annotation_id"]].append(r)
    complete, no_img = [], 0
    for tid, rs in by_task.items():
        n = len(rs[0]["action_reprs"])
        idx = sorted(int(r["target_action_index"]) for r in rs)
        if idx != list(range(n)):
            continue
        # a few rows in the dataset have no screenshot; skip those tasks entirely
        if any(not r.get("screenshot") or not r["screenshot"].get("bytes") for r in rs):
            no_img += 1
            continue
        complete.append(tid)
    if no_img:
        print(f"[process] {split}: skipped {no_img} complete tasks with a missing screenshot")
    rng = random.Random(seed)
    complete.sort()
    rng.shuffle(complete)

    out_dir = M2W_DIR / split
    frames_dir = out_dir / "frames"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    frames_dir.mkdir(parents=True)

    chosen, n_eval = [], 0
    for tid in complete:
        if n_eval >= target_steps:
            break
        rs = sorted(by_task[tid], key=lambda r: int(r["target_action_index"]))
        steps = []
        for r in rs:
            op = json.loads(r["operation"])
            cands = [parse_bbox(c) for c in r["pos_candidates"]]
            cands.sort(key=lambda c: not c["original"])          # original target first
            target = cands[0]["bbox"] if cands and cands[0]["bbox"][2] > 0 and cands[0]["bbox"][3] > 0 else None
            frame, s, top = make_frame(r["screenshot"]["bytes"], target, r["action_uid"])
            boxes = [b for b in (to_frame_coords(c["bbox"], s, top) for c in cands) if b is not None]
            visible = bool(boxes) and target_visible(frame, boxes[0])
            fname = f"{r['action_uid']}.jpg"
            frame.save(frames_dir / fname, quality=92)
            steps.append({
                "split": split,
                "task_id": tid,
                "task": r["confirmed_task"],
                "website": r["website"],
                "domain": r["domain"],
                "subdomain": r["subdomain"],
                "step_idx": int(r["target_action_index"]),
                "n_steps": len(r["action_reprs"]),
                "action_uid": r["action_uid"],
                "op": op["op"],
                "value": op.get("value", "") or "",
                "action_repr": " ".join(r["target_action_reprs"].split()),
                "gold_boxes": boxes,                      # [x, y, w, h] in frame pixels
                "target_visible": visible,
                "is_eval": visible,
                "frame": f"{split}/frames/{fname}",
                "crop_top": round(top, 1),
                "page_scale": round(s, 5),
            })
        chosen.append(steps)
        n_eval += sum(s["is_eval"] for s in steps)

    with open(out_dir / "steps.jsonl", "w", encoding="utf-8") as f:
        for steps in chosen:
            for s in steps:
                f.write(json.dumps(s) + "\n")
    n_all = sum(len(s) for s in chosen)
    print(f"[process] {split}: {len(complete)} complete tasks available, kept {len(chosen)} tasks, "
          f"{n_all} steps ({n_eval} evaluable)")
    if n_eval < target_steps:
        print(f"[process] WARNING: only {n_eval} evaluable steps (< {target_steps}); "
              f"download more shards with --shards if you need more.")
    return {"split": split, "tasks": len(chosen), "steps": n_all, "eval_steps": n_eval}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--process", action="store_true")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--shards", type=str, default=None,
                    help='JSON override, e.g. \'{"test_task":[0,1]}\'')
    ap.add_argument("--target-steps", type=int, default=300, help="evaluable steps per split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-raw", action="store_true", help="do not delete parquet files after processing")
    args = ap.parse_args()
    if not (args.download or args.process):
        ap.error("pass --download and/or --process")
    shards = dict(DEFAULT_SHARDS)
    if args.shards:
        shards.update(json.loads(args.shards))

    if args.download:
        download(args.splits, shards)
    if args.process:
        M2W_DIR.mkdir(parents=True, exist_ok=True)
        stats = [process_split(sp, args.target_steps, args.seed) for sp in args.splits]
        manifest = {"repo": REPO, "revision": (RAW_DIR / "REVISION").read_text().strip()
                    if (RAW_DIR / "REVISION").exists() else None,
                    "shards": shards, "seed": args.seed, "target_steps": args.target_steps,
                    "frame_size": [FRAME_W, FRAME_H], "splits": stats}
        man_path = M2W_DIR / "manifest.json"
        old = json.loads(man_path.read_text()) if man_path.exists() else {}
        old_splits = {s["split"]: s for s in old.get("splits", [])}
        old_splits.update({s["split"]: s for s in stats})
        manifest["splits"] = [old_splits[k] for k in SPLITS if k in old_splits]
        man_path.write_text(json.dumps(manifest, indent=2))
        if not args.keep_raw:
            for sp in args.splits:
                for f in (RAW_DIR / "data").glob(f"{sp}-*.parquet"):
                    f.unlink()
            print(f"[process] deleted raw parquet files for {args.splits}")


if __name__ == "__main__":
    main()
