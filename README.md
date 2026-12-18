# Pixels or Words? Screenshot-History Compression for GUI Agents

GUI agents built on vision-language models (VLMs) choose each action from the current
screenshot plus a history of past screenshots and actions. A single 1280×720 screenshot is
~1,200 visual tokens, so history quickly dominates the prompt. Recent papers compress it in
very different ways: downscaling old frames, dropping unchanged patches, or replacing screens
with text summaries. Each is evaluated with its own model, benchmark and budget.

This project compares those representations **head-to-head, on one frozen model, at matched
token budgets**. It asks: *at a fixed token budget, should an agent remember past screens as
compressed pixels, as words, or as a mix of both?*

📄 **Report:** [`paper/main.pdf`](paper/main.pdf) (6 pages, NeurIPS format)

![What each history representation looks like](paper/figs/representations.png)

## Setup

| | |
|---|---|
| Agent | Frozen **Qwen2.5-VL-3B-Instruct**, greedy decoding, no training |
| Data | **Multimodal-Mind2Web**: Cross-Task, Cross-Website and Cross-Domain test splits; 145 tasks, 908 scored steps (~300 per split) |
| History | The last 4 past screens; ground-truth past actions given as text (standard offline step-level evaluation) |
| Budget | Each method may spend at most B ∈ {10, 25, 50, 100}% of the full-history tokens (visual tokens reaching the LLM + summary text tokens) |
| Metrics | Element accuracy, operation F1 and step success rate; 95% task-level bootstrap CIs; paired McNemar tests with Holm correction; prefill latency and peak memory |

### Representations

| Method | Idea | How the budget is met |
|---|---|---|
| No history | Neither actions nor screens | — |
| Actions only | Past actions as text | 0 history tokens |
| Full history | All past screens at full resolution | 100% |
| Last-k frames | Most recent k full screens | k = ⌊B · n⌋ |
| **Pixels:** downscale | GUIPruner-style: older screens smaller | Token share ∝ 0.5^(age−1), water-filled under B |
| **Pixels:** click crop | Native-resolution crop around the element acted on | B · 1196 tokens per screen |
| **Pixels:** cross-frame diff | Training-free ReVision analogue: keep only 28×28 blocks that changed before the next screen | Most-changed blocks first; tokens dropped after the vision encoder with their original M-RoPE positions |
| **Words:** summaries | SecAgent-style zero-shot summary of each screen by the same model | Truncated to B · 1196 tokens per screen |
| **Hybrid** | Summaries for older screens, downscaled pixels for the 2 most recent | Summaries first, pixels from what remains |

## Results

![Accuracy vs. history budget](paper/figs/main_budget.png)

Step success rate (all splits, 908 steps):

| | 10% | 25% | 50% | 100% |
|---|---|---|---|---|
| No history | 0.130 | | | |
| **Actions only** | **0.177** | | | |
| Full history | | | | 0.065 |
| Last-k frames | 0.177 (k=0) | 0.148 | 0.116 | 0.065 |
| Pixels: downscale | 0.144 | 0.127 | 0.115 | 0.065 |
| Pixels: click crop | 0.144 | 0.117 | 0.104 | 0.065 |
| Pixels: cross-frame diff | **0.162** | 0.145 | 0.127 | 0.105 |
| Words: summaries | 0.155 | **0.156** | **0.156** | **0.156** |
| Hybrid | 0.149 | 0.122 | 0.115 | 0.075 |

**Key findings**

1. **Raw visual history hurts a frozen 3B agent.** Adding the past screens cuts step success
   from 17.7% (actions only) to 6.5% (p < 10⁻⁴). Every pixel method gets worse as it is given
   more tokens. The damage grows with trajectory length: from step 6 onward, full history
   reaches 1.6%, versus 12.1% for actions only.
2. **At matched budgets, words beat pixels.** Summaries are significantly better than downscaled
   screens at 25–100% budgets (Holm-corrected p ≤ 0.006) and tied at 10%. They lose only ~2 points
   relative to actions-only, the smallest loss of any representation that keeps screen information.
3. **Among pixels, keep what changed.** Cross-frame diff is the best pixel method at every budget,
   and even uncapped it uses half the tokens of full history while scoring 10.5% vs. 6.5%.
4. **The hybrid inherits its pixels' cost.** Summaries use little of the budget, so the hybrid
   spends almost all of it on recent pixels and ends up matching downscaling.
5. **Cost.** On an RTX A5000 with a full 4-screen window, prefill takes 0.41 s for actions only,
   0.46 s for summaries and 1.91 s for full history. Summaries need a one-time ~3.7 s
   generation per screen. Diff saves LLM tokens but not latency, because every frame still
   passes through the vision encoder.

![By trajectory position and split](paper/figs/position_split.png)

**Takeaway:** for frozen VLM agents, keep history textual. If screens are needed, send only what
changed. Whether this holds for agents trained with visual history is the main open question.

## Repository layout

```
gah/prep_mind2web.py   download test shards, crop 1280x720 viewports around targets, write steps.jsonl
gah/imaging.py         token arithmetic (1 token = 28x28 px), resizing, crops, block diffs
gah/history.py         all history representations and budget fitting
gah/prompt.py          agent prompt, summary prompt, action parser
gah/model.py           Qwen2.5-VL runner: visual-token dropping + KV-cached greedy decoding
gah/run.py             experiment grid: sharded, resumable, shares identical prompts
gah/metrics.py         element accuracy, operation F1, step success, error categories
gah/analyze.py         tables, bootstrap CIs, McNemar tests, plots
gah/viz.py             draw gold boxes / predictions on frames
paper/                 report source (LaTeX), figure/table generation, compiled PDF
setup/, slurm/         environment setup and Slurm jobs (UMIACS Nexus)
tests/                 logic tests and model tests
```

**Implementation check.** `tests/test_model.py` verifies that the custom decoder, which the diff
method needs for token dropping, yields exactly the argmax tokens of a cache-free forward pass of
the stock model. It also checks that dropping k visual tokens shortens the prompt by exactly k.
In transformers 4.57, `model.generate` for Qwen2.5-VL drifts from that forward pass by ~1–2
logits, so it is not used as the reference.

## Reproducing

Requires Linux with one NVIDIA GPU of ≥16 GB, and about 15 GB of disk.

```bash
bash setup/install.sh        # Python env (uv) + pinned packages; all caches stay inside the repo
bash setup/download.sh       # model + Mind2Web subset (fixed seed; revision recorded in data/mind2web/manifest.json)
python -m gah.run --run-name main --shard 0 --num-shards 1     # or: sbatch slurm/grid.sbatch (4 shards)
python -m gah.run --run-name latency --latency                  # clean latency/memory measurement
python -m gah.analyze --run results/main --latency results/latency
python paper/make_figs.py    # figures and tables for the report
```

The full grid is 27 configurations × 908 steps = 24,516 predictions. It took about 2 GPU-hours
per shard on four RTX A4000s, plus 0.8 GPU-hours for the summaries.

## Limitations

- One frozen 3B model. Models fine-tuned with screenshot histories, and larger models, may
  behave differently.
- Offline evaluation with ground-truth past actions, which makes actions-only a strong baseline.
- About 300 steps per split rather than the full test sets, and a 1280×720 viewport around each
  target.
- Training-free reimplementations of prior methods capture their core idea, not their training.
- Not evaluated: mobile benchmarks (AndroidControl) and the 7B model.
