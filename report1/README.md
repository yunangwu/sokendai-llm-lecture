# Report 1: UltraData-Math (synthetic math pre-training corpus)

**Assignment:** Pick a publicly available synthetic text corpus for LLM
pre-training and summarize it (one page).

**Dataset:** [openbmb/UltraData-Math](https://huggingface.co/datasets/openbmb/UltraData-Math)
(card read from revision `refs/pr/27`), Apache-2.0.

## Layout

```
report1/
├── scripts/
│   ├── fetch_samples.py          # samples + metadata via the HF dataset-viewer API
│   ├── trace_lineage.py          # L3 -> L2 -> L1 lineage tests on one shard per tier
│   ├── verify_lineage_pairs.py   # number-overlap check + null baseline
│   ├── show_lineage_pairs.py     # side-by-side viewer / markdown export
│   ├── fetch_benchmarks.py       # GSM8K / MATH500 targets + train controls, L3 shard pick
│   ├── contam_common.py          # shared tokenising / number helpers
│   ├── contamination_scan.py     # Exp A (13-gram) + Exp B candidates, one pass per shard
│   ├── contamination_summarize.py
│   ├── contamination_paraphrase.py  # Exp B local-window re-score vs chance
│   ├── format_alignment.py       # Exp C style features
│   └── contamination_figures.py
├── data/
│   ├── ultradata-math/           # dataset_info.json, lineage_shards.json, samples/ (first 200 rows/config)
│   ├── synth/                    # PleIAs/SYNTH: 200 random rows + viewer column stats
│   ├── benchmarks/               # GSM8K / MATH jsonl (gitignored, fetch_benchmarks.py)
│   └── raw/                      # full parquet shards (gitignored, ~1.4 GB)
├── results/
│   ├── lineage/                  # can L3 be traced to L2/L1? (see README there)
│   └── contamination/            # GSM8K/MATH500 contamination + format alignment
└── figures/                      # charts for the report
```

## Reproduce

```bash
uv sync
uv run python report1/scripts/fetch_samples.py --dataset ultradata-math --sample head --n 200
uv run python report1/scripts/fetch_samples.py --dataset synth --sample random --n 200 --seed 0
hf download openbmb/UltraData-Math --repo-type dataset --local-dir report1/data/raw \
  $(python3 -c 'import json;print(*json.load(open("report1/data/ultradata-math/lineage_shards.json")).values())')
uv run python report1/scripts/trace_lineage.py
uv run python report1/scripts/verify_lineage_pairs.py
# contamination (downloads 8 more L3 shards, ~5 GB)
uv run python report1/scripts/fetch_benchmarks.py
hf download openbmb/UltraData-Math --repo-type dataset --local-dir report1/data/raw \
  $(python3 -c 'import json;print(*json.load(open("report1/data/ultradata-math/contamination_shards.json")).values())')
cd report1/scripts && uv run python contamination_scan.py && uv run python contamination_summarize.py \
  && uv run python contamination_paraphrase.py && uv run python format_alignment.py \
  && uv run python contamination_figures.py
```

## Configs at a glance

| Config | Tier | Rows | Size (GB) | Fields |
|---|---|---:|---:|---|
| L3-QA-Synthetic | L3 synthetic | 27,113,894 | 67.7 | `uid`, `content` |
| L3-Conversation-Synthetic | L3 synthetic | 16,881,040 | 64.0 | `uid`, `content` |
| L3-Multi-Style-Synthetic | L3 synthetic | 11,445,446 | 58.5 | `uid`, `content` |
| L3-Textbook-Exercise-Synthetic | L3 synthetic | 26,005,670 | 73.9 | `uid`, `content` |
| L2-preview | L2 selected web | 13,707,851 | 128.3 | `content`, `quality_label` |
| L1 | L1 filtered web | 86,032,552 | 724.0 | `content`, `meta` (CC url, timestamp, …) |

## Note on the samples

The UltraData samples are the **first** 200 rows of each config, not a random
draw, so they come from the start of shard 0. Use `--sample random` before
drawing corpus-level conclusions from them.

## Findings so far

- **Lineage** ([results/lineage](results/lineage/)): L2 is a verbatim subset of L1
  (58 exact matches vs 59.7 expected). L3-QA mostly can't be traced: only ~1–2 %
  of the expected source links show up as verbatim carry-overs (OpenStax/AMC
  problems, data tables). Most L3 docs are new problems on the source's topic.
- **Contamination** ([results/contamination](results/contamination/)), 3.8 M L3 docs (~4.7 %):
  no GSM8K-test problem found verbatim or paraphrased; MATH500 rare (3 verbatim + 1
  paraphrase), and ~11× rarer than MATH-train problems in L3 (p = 0.0005) although L2
  web data has them at the train rate. **Format alignment:** 18 % of L3-QA docs are
  GSM8K-style word problems vs 0.6 % of L2 (~30×).
