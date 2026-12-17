"""Turn prediction files into tables and figures.

    python -m gah.analyze --run results/main [--latency results/latency]

Writes to <run>/analysis/:
    main_table.csv / .md      accuracy (with 95% task-level bootstrap CIs) + cost, per config & split
    by_position.csv / .md     step success by position in the trajectory
    mcnemar.csv               paired tests for key comparisons
    errors.csv                automatic error-type distribution per config
    cost.csv                  history tokens / prompt tokens / latency / memory per config
    summary_cost.json         cost of generating the text summaries
    fig_budget_<metric>.png   accuracy vs budget (one line per method), per split + all
    fig_tokens_<metric>.png   accuracy vs actual mean history tokens
    fig_position.png          step SR by trajectory position for selected configs
"""
import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .history import BUDGETS, BUDGETED_METHODS
from .paths import RESULTS_DIR, SPLIT_NAMES

METRICS = ("elem_acc", "op_f1", "step_sr")
METHOD_LABEL = {"none": "No history", "actions": "Actions only", "full": "Full history",
                "lastk": "Last-k frames", "downscale": "Pixels: downscale", "crop": "Pixels: click crops",
                "diff": "Pixels: cross-frame diff", "summary": "Words: summaries", "hybrid": "Hybrid"}
COLORS = {"lastk": "#7f7f7f", "downscale": "#1f77b4", "crop": "#17becf", "diff": "#9467bd",
          "summary": "#d62728", "hybrid": "#2ca02c"}
MARKERS = {"lastk": "s", "downscale": "o", "crop": "^", "diff": "v", "summary": "D", "hybrid": "*"}


def load(run_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(run_dir) / "preds_*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "step_sr" in r:
                    rows.append(r)
    if not rows:
        raise SystemExit(f"no predictions found in {run_dir}")
    df = pd.DataFrame(rows).drop_duplicates(["action_uid", "config"], keep="last")
    return df


def config_order(configs):
    fixed = [c for c in ("none", "actions", "full") if c in configs]
    rest = [f"{m}@{b}" for m in BUDGETED_METHODS for b in BUDGETS if f"{m}@{b}" in configs]
    return fixed + rest + sorted(set(configs) - set(fixed) - set(rest))


def bootstrap_ci(df, metric, n_boot=1000, seed=0):
    """95% CI resampling *tasks* (steps within a task are correlated)."""
    g = df.groupby("task_id")[metric].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    vals = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main_table(df, n_boot):
    out = []
    for split in ["all"] + sorted(df["split"].unique()):
        d = df if split == "all" else df[df["split"] == split]
        for cfg in config_order(d["config"].unique()):
            x = d[d["config"] == cfg]
            row = {"split": split, "config": cfg, "method": x["method"].iloc[0],
                   "budget": x["budget"].iloc[0], "n": len(x)}
            for m in METRICS:
                row[m] = x[m].mean()
                lo, hi = bootstrap_ci(x, m, n_boot)
                row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
            row["hist_tokens"] = x["history_tokens"].mean()
            row["hist_tokens_pct_of_full"] = 100 * x["history_tokens"].sum() / max(1, x["full_tokens"].sum())
            row["prompt_tokens"] = x["prompt_tokens"].mean()
            row["parse_fail"] = 1 - x["parsed_ok"].mean()
            out.append(row)
    return pd.DataFrame(out)


def position_bucket(t):
    return "1" if t == 0 else ("2-3" if t <= 2 else ("4-5" if t <= 4 else "6+"))


def by_position(df):
    d = df.copy()
    d["position"] = d["step_idx"].map(position_bucket)
    t = d.pivot_table(index="config", columns="position", values="step_sr", aggfunc="mean")
    n = d[d["config"] == d["config"].iloc[0]].groupby("position").size()
    t = t.reindex(config_order(t.index))
    t.loc["(n steps)"] = n
    return t[[c for c in ["1", "2-3", "4-5", "6+"] if c in t.columns]]


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired binary outcomes."""
    from scipy.stats import binomtest
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else binomtest(n01, n, 0.5).pvalue
    return n01, n10, p


def paired_tests(df):
    wide = df.pivot_table(index="action_uid", columns="config", values="step_sr")
    pairs = [("full", "actions"), ("full", "none"), ("actions", "none")]
    for b in BUDGETS:
        pairs += [(f"summary@{b}", f"downscale@{b}"), (f"hybrid@{b}", f"downscale@{b}"),
                  (f"hybrid@{b}", f"summary@{b}"), (f"downscale@{b}", "actions"),
                  (f"summary@{b}", "actions"), (f"diff@{b}", f"downscale@{b}"), (f"crop@{b}", f"downscale@{b}")]
    rows = []
    for a, b in pairs:
        if a in wide and b in wide:
            x = wide[[a, b]].dropna()
            n01, n10, p = mcnemar(x[a].to_numpy(), x[b].to_numpy())
            rows.append({"A": a, "B": b, "n": len(x), "A_sr": x[a].mean(), "B_sr": x[b].mean(),
                         "A_only_correct": n01, "B_only_correct": n10, "p_value": p})
    r = pd.DataFrame(rows)
    if len(r):   # Holm correction across all tests
        order = np.argsort(r["p_value"].to_numpy())
        m = len(r)
        adj = np.empty(m)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * r["p_value"].iloc[i]))
            adj[i] = running
        r["p_holm"] = adj
    return r


def cost_table(df, lat=None):
    g = df.groupby("config").agg(hist_tokens=("history_tokens", "mean"),
                                 hist_image_tokens=("history_image_tokens", "mean"),
                                 hist_text_tokens=("history_text_tokens", "mean"),
                                 prompt_tokens=("prompt_tokens", "mean"),
                                 peak_mem_mb=("peak_mem_mb", "mean"))
    computed = df[df["dedup_of"].isna()] if "dedup_of" in df else df
    g["prefill_s_grid"] = computed.groupby("config")["prefill_s"].mean()
    if lat is not None:
        lg = lat.groupby("config").agg(lat_prefill_s=("prefill_s", "mean"), lat_prefill_s_p50=("prefill_s", "median"),
                                       lat_total_s=("total_s", "mean"), lat_peak_mem_mb=("peak_mem_mb", "max"),
                                       lat_prompt_tokens=("prompt_tokens", "mean"),
                                       lat_hist_tokens=("history_tokens", "mean"))
        g = g.join(lg)
    return g.reindex(config_order(g.index))


def summary_cost(run_dir):
    recs = []
    for f in glob.glob(str(RESULTS_DIR / "summaries" / "*" / "*.jsonl")):
        for line in open(f, encoding="utf-8"):
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if not recs:
        return {}
    d = pd.DataFrame(recs).drop_duplicates("action_uid")
    return {"n_frames_summarized": len(d), "mean_gen_tokens": d["gen_tokens"].mean(),
            "mean_gen_seconds": d["gen_s"].mean(), "total_gen_hours": d["gen_s"].sum() / 3600,
            "mean_prompt_tokens": d["prompt_tokens"].mean(),
            "note": "one extra VLM call per past screen; amortized because each screen is summarized once"}


def plot_budget(tab, metric, path, x_mode="budget"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    splits = ["all"] + [s for s in sorted(tab["split"].unique()) if s != "all"]
    fig, axes = plt.subplots(1, len(splits), figsize=(4.6 * len(splits), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sp in zip(axes, splits):
        t = tab[tab["split"] == sp]
        for m in BUDGETED_METHODS:
            x = t[t["method"] == m].sort_values("budget")
            if not len(x):
                continue
            xs = x["budget"] if x_mode == "budget" else x["hist_tokens"]
            ax.plot(xs, x[metric], marker=MARKERS[m], color=COLORS[m], label=METHOD_LABEL[m], lw=1.8, ms=6)
            ax.fill_between(xs, x[f"{metric}_lo"], x[f"{metric}_hi"], color=COLORS[m], alpha=0.08)
        for ref, ls in (("none", ":"), ("actions", "--"), ("full", "-")):
            r = t[t["config"] == ref]
            if len(r):
                ax.axhline(r[metric].iloc[0], color="black", ls=ls, lw=1, alpha=0.7, label=METHOD_LABEL[ref])
        ax.set_title(SPLIT_NAMES.get(sp, "All splits"))
        if x_mode == "budget":
            ax.set_xscale("log")
            ax.set_xticks(BUDGETS)
            ax.set_xticklabels([f"{b}%" for b in BUDGETS])
            ax.set_xlabel("History token budget (% of full history)")
        else:
            ax.set_xlabel("Mean history tokens per step (actual)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel({"step_sr": "Step success rate", "elem_acc": "Element accuracy",
                        "op_f1": "Operation F1"}[metric])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_position(pos, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [c for c in ["none", "actions", "full", "downscale@25", "summary@25", "hybrid@25", "diff@25"]
            if c in pos.index]
    p = pos.loc[show]
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in show:
        ax.plot(p.columns, p.loc[c].to_numpy(), marker="o", label=c)
    ax.set_xlabel("Step position in trajectory")
    ax.set_ylabel("Step success rate")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def to_md(df, path, floatfmt=".3f"):
    try:
        path.write_text(df.to_markdown(floatfmt=floatfmt))
    except ImportError:   # tabulate not installed
        path.write_text(df.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RESULTS_DIR / "main"))
    ap.add_argument("--latency", default=None, help="latency run dir (optional)")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    df = load(run)
    print(f"loaded {len(df)} predictions, {df['action_uid'].nunique()} steps, {df['config'].nunique()} configs")
    counts = df.groupby("config").size()
    if counts.nunique() > 1:
        print("WARNING: configs have different numbers of steps (run incomplete?):")
        print(counts.to_string())

    tab = main_table(df, args.n_boot)
    tab.to_csv(out / "main_table.csv", index=False)
    show = tab[["split", "config", "n", "step_sr", "step_sr_lo", "step_sr_hi", "elem_acc", "op_f1",
                "hist_tokens", "hist_tokens_pct_of_full", "parse_fail"]]
    to_md(show, out / "main_table.md")

    pos = by_position(df)
    pos.to_csv(out / "by_position.csv")
    to_md(pos, out / "by_position.md")

    tests = paired_tests(df)
    tests.to_csv(out / "mcnemar.csv", index=False)

    err = df.groupby("config")["error_type"].value_counts(normalize=True).unstack(fill_value=0)
    err = err.reindex(config_order(err.index))
    err.to_csv(out / "errors.csv")

    lat = load(args.latency) if args.latency else None
    cost = cost_table(df, lat)
    cost.to_csv(out / "cost.csv")
    to_md(cost, out / "cost.md", ".2f")
    (out / "summary_cost.json").write_text(json.dumps(summary_cost(run), indent=2, default=float))

    for m in METRICS:
        plot_budget(tab, m, out / f"fig_budget_{m}.png", "budget")
        plot_budget(tab, m, out / f"fig_tokens_{m}.png", "tokens")
    plot_position(pos, out / "fig_position.png")

    pd.set_option("display.width", 200)
    print("\n=== Step success rate, all splits ===")
    a = tab[tab["split"] == "all"].set_index("config")
    print(a[["n", "step_sr", "step_sr_lo", "step_sr_hi", "elem_acc", "op_f1", "hist_tokens"]].round(3).to_string())
    print("\n=== By position (step SR) ===")
    print(pos.round(3).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
