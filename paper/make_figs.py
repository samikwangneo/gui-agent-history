"""Figures and LaTeX tables for the report, built from the copied Nexus results.

    python paper/make_figs.py            # reads results_nexus/, writes paper/figs + paper/tables
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gah import imaging  # noqa: E402
from gah.history import HistoryBuilder  # noqa: E402

RES = ROOT / "results_nexus" / "main" / "analysis"
FIG = ROOT / "paper" / "figs"
TAB = ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False})
METHODS = ["lastk", "downscale", "crop", "diff", "summary", "hybrid"]
LABEL = {"lastk": "Last-$k$ frames", "downscale": "Pixels: downscale", "crop": "Pixels: click crop",
         "diff": "Pixels: cross-frame diff", "summary": "Words: summaries", "hybrid": "Hybrid"}
COLOR = {"lastk": "#7f7f7f", "downscale": "#1f77b4", "crop": "#17becf", "diff": "#9467bd",
         "summary": "#d62728", "hybrid": "#2ca02c"}
MARK = {"lastk": "s", "downscale": "o", "crop": "^", "diff": "v", "summary": "D", "hybrid": "*"}
BUDGETS = [10, 25, 50, 100]

tab = pd.read_csv(RES / "main_table.csv")
pos = pd.read_csv(RES / "by_position.csv", index_col=0)
cost = pd.read_csv(RES / "cost.csv", index_col=0)
mc = pd.read_csv(RES / "mcnemar.csv")
allr = tab[tab["split"] == "all"].set_index("config")


def ref_lines(ax, t, metric):
    for cfg, ls, lab in (("actions", "--", "Actions only"), ("none", ":", "No history"), ("full", "-", "Full history")):
        ax.axhline(t.loc[cfg, metric], color="black", ls=ls, lw=0.9, alpha=0.75, label=lab)


# ---- Figure 2: main result (all splits): step SR vs budget, and vs actual tokens -------------
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25))
for k, (metric, ylab) in enumerate((("step_sr", "Step success rate"), ("elem_acc", "Element accuracy"))):
    ax = axes[k]
    for m in METHODS:
        x = [allr.loc[f"{m}@{b}", metric] for b in BUDGETS]
        lo = [allr.loc[f"{m}@{b}", f"{metric}_lo"] for b in BUDGETS]
        hi = [allr.loc[f"{m}@{b}", f"{metric}_hi"] for b in BUDGETS]
        ax.plot(BUDGETS, x, marker=MARK[m], color=COLOR[m], label=LABEL[m], lw=1.3, ms=4)
        ax.fill_between(BUDGETS, lo, hi, color=COLOR[m], alpha=0.06)
    ref_lines(ax, allr, metric)
    ax.set_xscale("log"); ax.set_xticks(BUDGETS); ax.set_xticklabels([f"{b}%" for b in BUDGETS])
    ax.minorticks_off()
    ax.set_xlabel("History token budget $B$"); ax.set_ylabel(ylab); ax.grid(alpha=0.25)
ax = axes[2]
for m in METHODS:
    xs = [allr.loc[f"{m}@{b}", "hist_tokens"] for b in BUDGETS]
    ys = [allr.loc[f"{m}@{b}", "step_sr"] for b in BUDGETS]
    ax.plot(np.maximum(xs, 1), ys, marker=MARK[m], color=COLOR[m], lw=1.3, ms=4)
ref_lines(ax, allr, "step_sr")
ax.set_xscale("log"); ax.set_xlabel("Actual history tokens / step"); ax.set_ylabel("Step success rate")
ax.grid(alpha=0.25)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.13))
fig.tight_layout(w_pad=1.2)
fig.savefig(FIG / "main_budget.pdf", bbox_inches="tight")
fig.savefig(FIG / "main_budget.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ---- Figure 3: by trajectory position + per split ------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.05, 1.4]})
ax = axes[0]
show = [("none", "No history", "black", ":"), ("actions", "Actions only", "black", "--"),
        ("full", "Full history", "black", "-"), ("downscale@25", "Downscale 25%", COLOR["downscale"], "-"),
        ("diff@25", "Diff 25%", COLOR["diff"], "-"), ("summary@25", "Summaries 25%", COLOR["summary"], "-")]
cols = [c for c in ["1", "2-3", "4-5", "6+"] if c in pos.columns]
for cfg, lab, c, ls in show:
    ax.plot(cols, pos.loc[cfg, cols].to_numpy(), marker="o", ms=3.5, color=c, ls=ls, label=lab, lw=1.2)
n = pos.loc["(n steps)", cols].astype(int).tolist()
ax.set_xticks(range(len(cols)))
ax.set_xticklabels([f"{c}\n(n={k})" for c, k in zip(cols, n)])
ax.set_xlabel("Step index in trajectory"); ax.set_ylabel("Step success rate"); ax.grid(alpha=0.25)
ax.legend(frameon=False, ncol=2, fontsize=6.0, loc="upper right"); ax.set_ylim(0, 0.34)
ax = axes[1]
splits = [("test_task", "Cross-Task"), ("test_website", "Cross-Website"), ("test_domain", "Cross-Domain")]
cfgs = [("none", "No hist.", "#bbbbbb"), ("actions", "Actions", "#555555"), ("full", "Full", "#000000"),
        ("downscale@10", "Downscale 10%", COLOR["downscale"]), ("diff@10", "Diff 10%", COLOR["diff"]),
        ("summary@25", "Summary 25%", COLOR["summary"]), ("hybrid@10", "Hybrid 10%", COLOR["hybrid"])]
w = 0.11
for j, (cfg, lab, c) in enumerate(cfgs):
    vals = [tab[(tab.split == s) & (tab.config == cfg)]["step_sr"].iloc[0] for s, _ in splits]
    ax.bar(np.arange(3) + (j - 3) * w, vals, w, color=c, label=lab)
ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in splits]); ax.set_ylabel("Step success rate")
ax.legend(frameon=False, ncol=3, fontsize=6.0, loc="upper left")
ax.set_ylim(0, 0.40); ax.grid(axis="y", alpha=0.25)
fig.tight_layout(w_pad=1.5)
fig.savefig(FIG / "position_split.pdf", bbox_inches="tight")
fig.savefig(FIG / "position_split.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ---- Table 1: step SR (elem acc) per method x budget -----------------------------------------
best = {b: max(allr.loc[f"{m}@{b}", "step_sr"] for m in METHODS) for b in BUDGETS}
lines = []
for cfg, lab in (("none", "No history"), ("actions", "Actions only"), ("full", "Full history")):
    r = allr.loc[cfg]
    lines.append(f"{lab} & \\multicolumn{{4}}{{c}}{{{r.step_sr:.3f} \\;/\\; {r.elem_acc:.3f}}} & "
                 f"{r.hist_tokens:.0f} \\\\")
lines.append("\\midrule")
for m in METHODS:
    cells = []
    for b in BUDGETS:
        r = allr.loc[f"{m}@{b}"]
        s = f"{r.step_sr:.3f}"
        if abs(r.step_sr - best[b]) < 1e-9:
            s = f"\\textbf{{{s}}}"
        cells.append(f"{s} / {r.elem_acc:.3f}")
    toks = "--".join(f"{allr.loc[f'{m}@{b}', 'hist_tokens']:.0f}" for b in (10, 100))
    lab = LABEL[m].replace("$k$", "$k$")
    lines.append(f"{lab} & " + " & ".join(cells) + f" & {toks} \\\\")
(TAB / "main.tex").write_text("\n".join(lines) + "\n")

# ---- Table 2: cost (latency run) ---------------------------------------------------------------
rows = []
for cfg, lab in (("actions", "Actions only"), ("full", "Full history"), ("lastk@25", "Last-$k$ 25\\%"),
                 ("downscale@25", "Downscale 25\\%"), ("crop@25", "Crop 25\\%"),
                 ("diff@25", "Diff 25\\%"), ("summary@25", "Summary 25\\%"), ("hybrid@25", "Hybrid 25\\%")):
    r = cost.loc[cfg]
    rows.append(f"{lab} & {r.lat_hist_tokens:.0f} & {r.lat_prompt_tokens:.0f} & {r.lat_prefill_s:.2f} & "
                f"{r.lat_total_s:.2f} & {r.lat_peak_mem_mb / 1024:.2f} \\\\")
(TAB / "cost.tex").write_text("\n".join(rows) + "\n")

# ---- Table 3: error types ------------------------------------------------------------------------
err = pd.read_csv(RES / "errors.csv", index_col=0)
rows = []
for cfg, lab in (("none", "No history"), ("actions", "Actions only"), ("full", "Full history"),
                 ("downscale@25", "Downscale 25\\%"), ("diff@25", "Diff 25\\%"), ("summary@25", "Summaries 25\\%")):
    r = err.loc[cfg]
    rows.append(f"{lab} & {100 * r.correct:.1f} & {100 * r.wrong_element:.1f} & {100 * r.wrong_op:.1f} & "
                f"{100 * r.wrong_value:.1f} & {100 * r.repeat_prev:.1f} & {100 * r.skip_ahead:.1f} \\\\")
(TAB / "errors.tex").write_text("\n".join(rows) + "\n")

# ---- numbers quoted in the text -------------------------------------------------------------------
def p(a, b):
    r = mc[(mc.A == a) & (mc.B == b)]
    return float(r.p_value.iloc[0]), float(r.p_holm.iloc[0])


nums = {k: float(v) for k, v in allr["step_sr"].items()}
nums.update({f"p_{a}_vs_{b}": p(a, b) for a, b in [("full", "actions"), ("summary@25", "downscale@25"),
                                                     ("summary@10", "downscale@10"), ("diff@10", "downscale@10"),
                                                     ("diff@25", "downscale@25"), ("summary@25", "actions"),
                                                     ("downscale@10", "actions"), ("hybrid@25", "summary@25"),
                                                     ("actions", "none")]})
(TAB / "numbers.json").write_text(json.dumps(nums, indent=1))


# ---- Figure 1: what each representation looks like (one past screen, 25% budget) -------------
def qualitative():
    steps = [json.loads(l) for l in open(ROOT / "data/mind2web/test_task/steps.jsonl", encoding="utf-8")]
    task = [s for s in steps if s["task_id"].startswith("1c2baca4")]
    task.sort(key=lambda s: s["step_idx"])
    dims = imaging.native_dims(1280, 720)
    base = {}

    def load(p):
        if p not in base:
            base[p] = imaging.resize(Image.open(ROOT / "data/mind2web" / task[p]["frame"]).convert("RGB"), *dims)
        return base[p]

    summ_path = ROOT / "paper" / "example_summary.txt"
    summary = summ_path.read_text().strip() if summ_path.exists() else "(summary)"
    b = HistoryBuilder(dims, 4, load_base=load, get_summary=lambda p: summary,
                       count_tokens=lambda s: int(len(s.split()) * 1.3), truncate=lambda s, n: s)
    t, p = 5, 4
    panels = [("Full screen (1196 tok)", load(p), None)]
    for cfg, title in (("downscale@25", "Downscale"), ("crop@25", "Click crop"), ("diff@25", "Cross-frame diff")):
        plan = b.build(task, t, cfg)
        e = [x for x in plan.entries if x.step_idx == p][0]
        spec = e.image
        if spec.crop is not None:
            im = load(p).crop(spec.crop)
        else:
            im = imaging.resize(load(p), spec.width, spec.height)
        if spec.keep is not None:   # gray out dropped tokens
            a = np.asarray(im).copy()
            for (r, c), k in np.ndenumerate(spec.keep):
                if not k:
                    a[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = (0.25 * a[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28]
                                                                   + 0.75 * 235).astype(np.uint8)
            im = Image.fromarray(a)
        panels.append((f"{title} ({e.tokens} tok)", im, spec))
    fig = plt.figure(figsize=(7.0, 2.75))
    gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.06)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1:])]
    for ax, (title, im, spec) in zip(axes[:4], panels):
        if spec is not None and spec.crop is None and spec.keep is None:  # downscaled: show true size on a canvas
            canvas = Image.new("RGB", dims, "white")
            canvas.paste(im, (0, 0))
            ImageDraw.Draw(canvas).rectangle([0, 0, im.width - 1, im.height - 1], outline=(31, 119, 180), width=6)
            im = canvas
        if spec is not None and spec.crop is not None:   # crop: show where it sits in the screen
            canvas = Image.new("RGB", dims, "white")
            canvas.paste(im, spec.crop[:2])
            ImageDraw.Draw(canvas).rectangle(list(spec.crop), outline=(23, 190, 207), width=6)
            im = canvas
        ax.imshow(im); ax.set_title(title, fontsize=7.5); ax.axis("off")
    ax = axes[4]; ax.axis("off")
    import textwrap
    txt = "\n".join(textwrap.wrap(summary, 105))
    ax.text(0.02, 0.88, txt, va="top", ha="left", fontsize=6.6, family="serif", transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", fc="#fdf0f0", ec="#d62728", lw=0.7))
    ax.set_title(f"Text summary ({len(summary.split())} words, ~100 tok)", fontsize=7.5)
    fig.savefig(FIG / "representations.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG / "representations.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


qualitative()
print("wrote", FIG, TAB)
