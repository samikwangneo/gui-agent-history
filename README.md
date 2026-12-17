# Pixels or Words? Screenshot-history compression for GUI agents

CMSC848K project. A **training-free, inference-only** harness around a frozen
**Qwen2.5-VL-3B-Instruct** in which only the *history representation* changes. Every
method gets the same history-token budget B ∈ {10, 25, 50, 100}% of full history, on
**Multimodal-Mind2Web** (cross-task / cross-website / cross-domain).

---

## Runbook (Nexus) — what you actually do

All commands run from the repo folder on Nexus. Total hands-on time ≈ 30 min; GPU time ≈ one night.

### 0. Get the code onto Nexus (once)
```bash
# on your laptop: connect the UMD GlobalProtect VPN, then
ssh <your-username>@nexusclass.umiacs.umd.edu

# on Nexus: make an SSH key and add it to GitHub (Settings -> SSH and GPG keys -> New SSH key)
ssh-keygen -t ed25519 -C nexus -f ~/.ssh/id_ed25519 -N ""
cat ~/.ssh/id_ed25519.pub        # paste this into GitHub
git clone git@github.com:samikwangneo/gui-agent-history.git
cd gui-agent-history
```

### 1. Install (login node, ~10 min, ~6 GB)
```bash
bash setup/install.sh
```
Ends with `131 passed`. Everything (Python, packages, caches) lives inside the repo folder.

### 2. Download model + data (login node, ~10–15 min, ~8 GB)
```bash
bash setup/download.sh
```
Downloads Qwen2.5-VL-3B (~7.5 GB) and 2 parquet shards per Mind2Web test split (deleted
after processing), crops the viewports automatically, and prints the number of tasks/steps.
It also writes 6 sample images with the gold target box drawn in green to `results/viz/`:
open two of them (`scp` them to your laptop, or use VS Code Remote) — the green box should
sit on a real element.

### 3. Smoke test (GPU, ~15 min)
```bash
mkdir -p logs
sbatch slurm/smoke.sbatch
squeue -u $USER                      # wait until it's gone
tail -30 logs/gah-smoke-*.out        # must end with "SMOKE TEST OK"
```

### 4. Overnight run
```bash
bash slurm/submit_all.sh             # 4 grid shards (1 GPU each) + latency job
bash slurm/status.sh                 # check progress any time
```
Expected: each grid shard ~2–5 h on an A4000/A5000. The latency job waits until a GPU frees
up (class accounts can use 4 GPUs at once) — `QOSMaxGpuPerUserLimit` in squeue is normal.

**If a job fails or times out:** just run `sbatch slurm/grid.sbatch` again (or
`sbatch --array=2 slurm/grid.sbatch` for one shard). Finished predictions are skipped.

### 5. Analysis (login node, ~1 min)
```bash
source setup/env.sh
python -m gah.analyze --run results/main --latency results/latency
python -m gah.viz --preds results/main --config full --errors-only --n 40 --out results/main/analysis/errors_viz
```
Copy results to your laptop (run on the laptop):
```bash
scp -r <user>@nexusclass.umiacs.umd.edu:~/gui-agent-history/results/main/analysis ./analysis
```

### 6. Error analysis (manual, ~1 h)
`results/main/analysis/errors.csv` has automatic error categories per config
(wrong_element / repeat_prev / skip_ahead / wrong_op / wrong_value / parse_fail).
`errors_viz/` has 40 failure images (green = gold box, red = prediction) to hand-label.

---

## What is in the box

```
gah/prep_mind2web.py  download shards, auto-crop 1280x720 viewports, write steps.jsonl
gah/imaging.py        token arithmetic (1 token = 28x28 px), resizing, crops, block diffs
gah/history.py        all history methods + budget fitting          <- the core of the project
gah/prompt.py         prompt, summary prompt, robust action parser
gah/model.py          Qwen2.5-VL runner: visual-token dropping + greedy decode with KV cache
gah/run.py            experiment grid: sharded, resumable, deduplicates identical prompts
gah/metrics.py        element accuracy, operation F1, step success rate, error categories
gah/analyze.py        tables, bootstrap CIs, McNemar tests, plots
gah/viz.py            draw gold boxes / predictions on frames
setup/                install.sh, download.sh, env.sh (keeps all caches inside the repo)
slurm/                smoke / grid / latency jobs, submit_all.sh, status.sh
tests/                logic tests (no GPU) and model tests
```

## Experimental setup (for the write-up)

**Data.** Multimodal-Mind2Web test splits (HF `osunlp/Multimodal-Mind2Web`, revision recorded
in `data/mind2web/manifest.json`). Two parquet shards per split; only complete tasks are kept;
tasks are sampled with seed 0 until each split has ≥300 evaluable steps (~900 total).
Screenshots in the dataset are full pages (up to ~58k px tall), so each step gets one
1280×720 viewport that contains the target element: the top of the page if the target is
visible there, else the page is "scrolled" so the target sits at a seeded-random height.
Steps are excluded from scoring (but kept as history) if the target has no bounding box or
the box is blank in the screenshot (std < 2, e.g. a dropdown menu the screenshot did not
capture); ~10–20% of steps.

**Agent.** Frozen Qwen2.5-VL-3B-Instruct, bf16, SDPA attention, greedy decoding, 64 new tokens.
The current screen is always given at full resolution (1288×728 → 1196 visual tokens).
Ground-truth past actions are given as text (standard offline step-level evaluation) to every
method except *No history*. Output is JSON `{"action", "point", "value"}`; coordinates are in
the pixel space of the current screen.

**History window and budget.** The last W=4 past screens. Full history costs
T_full = n_past × 1196 tokens; at budget B a method may spend ≤ ⌊B·T_full⌋ history tokens
(visual tokens that reach the LLM + summary text tokens). Past actions are not counted
(identical across methods). Every record stores the exact tokens used.

| Method | Config | How the budget is met |
|---|---|---|
| No history | `none` | no actions, no screens |
| Actions only | `actions` | 0 history tokens |
| Full history | `full` | 100% |
| Last-k frames | `lastk@B` | k = ⌊B·n_past⌋ most recent full screens |
| Pixels: age-based downscaling (GUIPruner-style) | `downscale@B` | token share ∝ 0.5^(age−1), water-filled under B, aspect ratio kept |
| Pixels: click crops | `crop@B` | native-resolution crop centred on each past step's target, B/n tokens each |
| Pixels: cross-frame diff (training-free ReVision analogue) | `diff@B` | keep only 28×28 blocks that changed before the next screen (mean abs diff > 3/255), most-changed first, ≤ B/n tokens; dropped **after the vision encoder** with original M-RoPE positions kept |
| Words: summaries (SecAgent-style) | `summary@B` | zero-shot summary of each past screen by the same frozen model (≤120 words, most important first), truncated to B/n tokens; generation cost in `summary_cost.json` |
| Hybrid (new) | `hybrid@B` | summaries for screens of age ≥3, downscaled pixels for the 2 most recent, from the remaining budget |

At B=100, `lastk/downscale/crop` equal `full` (identical prompts are run once and shared —
`dedup_of` in the records). `diff@100` and `summary@100` use their natural length
(≤ full), so they usually spend less than the budget; the plots against *actual* tokens
(`fig_tokens_*.png`) show this.

**Metrics.** Element accuracy (click point inside a gold box), operation F1 (token F1 of
"OP value", Mind2Web style), step success rate (element correct ∧ op correct ∧ value exact).
95% CIs by bootstrap over *tasks*; paired exact McNemar tests with Holm correction.
Cost: history tokens/step, prompt tokens, prefill latency and peak GPU memory (dedicated
run on one GPU type, batch 1, warm-up, no sharing between configs, 30 steps/split with a full
4-screen window).

**Implementation check.** `tests/test_model.py` verifies that the custom decoder (needed for
token dropping) produces exactly the argmax tokens of a cache-free forward pass of the stock
HF model, and that dropping k visual tokens shortens the prompt by exactly k.
(Note: in transformers 4.57, `model.generate` for Qwen2.5-VL drifts from the cache-free
forward by ~1–2 logits; we use the cache-free forward as the reference.)

**Differences from the proposal.** AndroidControl dropped (the official release is a ~47 GB
download with no test-only subset; does not fit the 30 GB quota). 7B repeat left to future
work. Mind2Web evaluated on ~300 steps per split instead of the full test sets. A *No history*
baseline was added.

## Running locally (CPU, for debugging only)
```bash
uv venv .venv --python 3.11 && uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && uv pip install -r requirements.txt
python -m pytest tests/test_logic.py -q
python -m gah.run --run-name local --splits test_task --max-steps 2 --frame-scale 0.35
```
