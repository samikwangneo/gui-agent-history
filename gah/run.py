"""Run the experiment grid (all history methods x budgets) on prepared Mind2Web steps.

Work is split into shards by *task*, so each shard can run as its own Slurm job and all
steps of a task (and their summaries) stay in one shard. Results are appended one JSON
line per (step, config) and a restarted job skips what is already done.

Examples
    # smoke test: 10 steps, a few configs
    python -m gah.run --run-name smoke --max-steps 10 --configs none actions full summary@25 diff@25
    # one shard of the full grid
    python -m gah.run --run-name main --shard 0 --num-shards 4
    # latency/memory measurement on a fixed subset (no dedup, warm-up first)
    python -m gah.run --run-name latency --latency
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

from . import imaging, metrics
from .history import HistoryBuilder, all_configs, parse_config, WINDOW
from .paths import M2W_DIR, MODEL_DIR, RESULTS_DIR, SPLITS
from .prompt import SUMMARY_PROMPT, build_content, parse_action

FRAME_W, FRAME_H = 1280, 720


def load_tasks(splits):
    tasks = []
    for sp in splits:
        path = M2W_DIR / sp / "steps.jsonl"
        if not path.exists():
            sys.exit(f"missing {path}; run `python -m gah.prep_mind2web --download --process` first")
        by = defaultdict(list)
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                by[s["task_id"]].append(s)
        for tid in sorted(by):
            tasks.append(sorted(by[tid], key=lambda s: s["step_idx"]))
    return tasks


def shard_tasks(tasks, shard, num_shards):
    """Greedy balance by number of evaluable steps (deterministic)."""
    loads = [0] * num_shards
    assign = defaultdict(list)
    order = sorted(range(len(tasks)), key=lambda i: (-sum(s["is_eval"] for s in tasks[i]),
                                                       tasks[i][0]["split"], tasks[i][0]["task_id"]))
    for i in order:
        j = min(range(num_shards), key=lambda k: (loads[k], k))
        assign[j].append(i)
        loads[j] += sum(s["is_eval"] for s in tasks[i])
    return [tasks[i] for i in sorted(assign[shard])]


class FrameCache:
    def __init__(self, dims):
        self.dims = dims
        self.cache = {}

    def base(self, step):
        key = step["frame"]
        if key not in self.cache:
            if len(self.cache) > 64:
                self.cache.clear()
            im = Image.open(M2W_DIR / step["frame"]).convert("RGB")
            self.cache[key] = imaging.resize(im, *self.dims)
        return self.cache[key]

    def render(self, step, spec):
        base = self.base(step)
        if spec.crop is not None:
            im = base.crop(spec.crop)
            assert im.size == (spec.width, spec.height), (im.size, spec.width, spec.height)
            return im
        return imaging.resize(base, spec.width, spec.height)


class SummaryStore:
    """Per-frame summaries, generated lazily by the same frozen model and cached on disk
    (results/summaries/<tag>/*.jsonl). Generation cost is recorded with each summary."""

    def __init__(self, runner, frames, tag, writer_name, max_new_tokens=200):
        self.runner, self.frames = runner, frames
        self.dir = RESULTS_DIR / "summaries" / tag
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{writer_name}.jsonl"
        self.max_new_tokens = max_new_tokens
        self.data = {}
        for p in glob.glob(str(self.dir / "*.jsonl")):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        self.data[r["action_uid"]] = r
                    except json.JSONDecodeError:
                        pass   # partially written last line of a killed job

    def get(self, step):
        uid = step["action_uid"]
        if uid not in self.data:
            img = self.frames.base(step)
            content = [{"type": "image"}, {"type": "text", "text": SUMMARY_PROMPT.format(task=step["task"])}]
            r = self.runner.generate(content, [img], max_new_tokens=self.max_new_tokens, system=None)
            rec = {"action_uid": uid, "split": step["split"], "task_id": step["task_id"],
                   "summary": " ".join(r["text"].split()), "gen_tokens": r["new_tokens"],
                   "prompt_tokens": r["prompt_tokens"], "gen_s": r["total_s"], "peak_mem_mb": r["peak_mem_mb"]}
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self.data[uid] = rec
        return self.data[uid]["summary"]


def content_signature(content, images_specs):
    sig = []
    it = iter(images_specs)
    for c in content:
        if c["type"] == "text":
            sig.append(("t", c["text"]))
        else:
            spec = next(it)
            sig.append(spec if isinstance(spec, tuple) else spec)
    return tuple(sig)


def run_step(runner, frames, builder, steps, t, config, max_new_tokens):
    step = steps[t]
    plan = builder.build(steps, t, config)
    cur_dims = frames.dims
    content = build_content(step["task"], steps, t, plan, cur_dims)
    images, masks, sigs = [], [], []
    for c in content:
        if c["type"] != "image":
            continue
        spec = c["spec"]
        if spec == "current":
            images.append(frames.base(step))
            masks.append(None)
            sigs.append(("img", "current", step["action_uid"]))
        else:
            images.append(frames.render(steps[spec.step_idx], spec))
            masks.append(spec.keep)
            sigs.append(spec.signature())
    sig = content_signature(content, sigs)
    return plan, content, images, masks, sig


def score_record(step, steps, gen, plan, config, cur_dims):
    act = parse_action(gen["text"])
    pt = None
    if act["point"] is not None:
        x, y = act["point"]
        pt = (x * FRAME_W / cur_dims[0], y * FRAME_H / cur_dims[1])
    s = metrics.score(step, pt, act["op"], act["value"])
    err = metrics.error_type(step, steps, pt, act["op"], act["value"], act["ok"], s)
    method, budget = parse_config(config)
    return {
        "split": step["split"], "task_id": step["task_id"], "action_uid": step["action_uid"],
        "step_idx": step["step_idx"], "n_steps": step["n_steps"], "website": step["website"],
        "domain": step["domain"], "config": config, "method": method, "budget": budget,
        "raw_output": gen["text"], "pred_op": act["op"], "pred_value": act["value"],
        "pred_point": None if pt is None else [round(pt[0], 1), round(pt[1], 1)],
        "parsed_ok": act["ok"], **s, "error_type": err,
        "gold_op": step["op"], "gold_value": step["value"],
        "n_past": plan.n_past, "full_tokens": plan.full_tokens, "budget_tokens": plan.budget_tokens,
        "history_tokens": plan.history_tokens,
        "history_image_tokens": sum(e.tokens for e in plan.entries if e.kind == "image"),
        "history_text_tokens": sum(e.tokens for e in plan.entries if e.kind == "summary"),
        "entries": [[e.step_idx, e.kind, e.tokens, e.note] for e in plan.entries],
        "prompt_tokens": gen["prompt_tokens"], "image_tokens_kept": gen["image_tokens_kept"],
        "prefill_s": round(gen["prefill_s"], 4), "total_s": round(gen["total_s"], 4),
        "peak_mem_mb": None if gen["peak_mem_mb"] is None else round(gen["peak_mem_mb"], 1),
        "new_tokens": gen["new_tokens"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--configs", nargs="+", default=None, help="default: all configs")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=None, help="evaluable steps per shard (smoke tests)")
    ap.add_argument("--min-step", type=int, default=0, help="only evaluate steps with step_idx >= this")
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--frame-scale", type=float, default=1.0,
                    help="scale of the 1280x720 frames given to the model (use <1 only for CPU tests)")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--model", default=str(MODEL_DIR))
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--latency", action="store_true",
                    help="latency mode: steps with a full history window only, N per split, no dedup, warm-up")
    ap.add_argument("--latency-steps", type=int, default=30, help="per split, in --latency mode")
    args = ap.parse_args()

    configs = args.configs or all_configs()
    for c in configs:
        m, b = parse_config(c)
        if m not in ("none", "actions", "full", "lastk", "downscale", "crop", "diff", "summary", "hybrid"):
            ap.error(f"unknown config {c}")

    tasks = load_tasks(args.splits)
    tasks = shard_tasks(tasks, args.shard, args.num_shards)

    # which (task, t) pairs to evaluate
    todo = []
    for steps in tasks:
        for t, s in enumerate(steps):
            if s["is_eval"] and t >= args.min_step:
                todo.append((steps, t))
    if args.latency:
        args.no_dedup = True
        per_split = defaultdict(list)
        for steps, t in todo:
            if t >= args.window:
                per_split[steps[t]["split"]].append((steps, t))
        todo = [x for sp in args.splits for x in per_split[sp][: args.latency_steps]]
    if args.max_steps:
        todo = todo[: args.max_steps]

    out_dir = RESULTS_DIR / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"preds_shard{args.shard}of{args.num_shards}.jsonl"
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["action_uid"], r["config"]))
                except json.JSONDecodeError:
                    pass
    remaining = sum(1 for steps, t in todo for c in configs if (steps[t]["action_uid"], c) not in done)
    print(f"[run] {args.run_name} shard {args.shard}/{args.num_shards}: {len(tasks)} tasks, "
          f"{len(todo)} steps x {len(configs)} configs, {remaining} to do, output {out_path}", flush=True)
    if remaining == 0:
        print("[run] nothing to do")
        return

    from .model import QwenRunner  # heavy import after arg checks
    runner = QwenRunner(args.model, args.device, args.dtype)
    dims = imaging.native_dims(FRAME_W, FRAME_H, args.frame_scale)
    frames = FrameCache(dims)
    tag = f"{Path(args.model).name}_{dims[0]}x{dims[1]}"
    summaries = SummaryStore(runner, frames, tag, f"{args.run_name}_shard{args.shard}of{args.num_shards}")

    meta = {"args": vars(args), "frame_dims": dims, "frame_tokens": imaging.tokens_for(*dims),
            "configs": configs, "device": runner.device, "dtype": str(runner.dtype),
            "gpu": None, "host": os.environ.get("HOSTNAME") or os.environ.get("COMPUTERNAME"),
            "slurm_job": os.environ.get("SLURM_JOB_ID")}
    import torch
    if torch.cuda.is_available():
        meta["gpu"] = torch.cuda.get_device_name(0)
    (out_dir / f"meta_shard{args.shard}of{args.num_shards}.json").write_text(json.dumps(meta, indent=2))

    cur_steps = None
    builder = None
    if args.latency:   # warm-up so the first measured call is not slow
        steps, t = todo[0]
        builder = HistoryBuilder(dims, args.window, load_base=lambda p: frames.base(steps[p]),
                                 get_summary=lambda p: summaries.get(steps[p]),
                                 count_tokens=runner.count_tokens, truncate=runner.truncate)
        for _ in range(3):
            _, content, images, masks, _ = run_step(runner, frames, builder, steps, t, "full", args.max_new_tokens)
            runner.generate(content, images, masks, max_new_tokens=args.max_new_tokens)

    t_start = time.time()
    n_done = 0
    agg = defaultdict(lambda: [0, 0.0])
    with open(out_path, "a", encoding="utf-8") as fout:
        for k, (steps, t) in enumerate(todo):
            if steps is not cur_steps:
                cur_steps = steps
                builder = HistoryBuilder(dims, args.window,
                                         load_base=lambda p, st=steps: frames.base(st[p]),
                                         get_summary=lambda p, st=steps: summaries.get(st[p]),
                                         count_tokens=runner.count_tokens, truncate=runner.truncate)
            step = steps[t]
            cache = {}
            for config in configs:
                if (step["action_uid"], config) in done:
                    continue
                try:
                    plan, content, images, masks, sig = run_step(runner, frames, builder, steps, t, config,
                                                                 args.max_new_tokens)
                    if not args.no_dedup and sig in cache:
                        gen, dedup_of = cache[sig]
                        gen = dict(gen)
                    else:
                        gen = runner.generate(content, images, masks, max_new_tokens=args.max_new_tokens)
                        dedup_of = None
                        cache[sig] = (gen, config)
                    rec = score_record(step, steps, gen, plan, config, dims)
                    rec["dedup_of"] = dedup_of
                    rec["n_images"] = len(images)
                except Exception as e:  # keep going; record the failure
                    import traceback
                    traceback.print_exc()
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                    rec = {"split": step["split"], "task_id": step["task_id"], "action_uid": step["action_uid"],
                           "step_idx": step["step_idx"], "config": config, "error": repr(e)[:500]}
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                n_done += 1
                if "step_sr" in rec:
                    agg[config][0] += 1
                    agg[config][1] += rec["step_sr"]
            el = time.time() - t_start
            rate = n_done / max(el, 1e-9)
            left = remaining - n_done
            print(f"[run] step {k + 1}/{len(todo)} ({step['split']} t={t}) | {n_done} preds, "
                  f"{rate * 60:.1f}/min, ETA {left / max(rate, 1e-9) / 3600:.2f} h", flush=True)
    print("[run] finished. step SR so far (this shard):")
    for c in configs:
        n, s = agg[c]
        if n:
            print(f"  {c:14s} n={n:4d}  step_sr={s / n:.3f}")


if __name__ == "__main__":
    main()
