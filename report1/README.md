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
│   └── show_lineage_pairs.py     # side-by-side viewer / markdown export
├── data/
│   ├── ultradata-math/           # dataset_info.json, lineage_shards.json, samples/ (first 200 rows/config)
│   ├── synth/                    # PleIAs/SYNTH: 200 random rows + viewer column stats
│   └── raw/                      # full parquet shards (gitignored, ~1.4 GB)
├── results/
│   └── lineage/                  # can L3 be traced to L2/L1? (see README there)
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
