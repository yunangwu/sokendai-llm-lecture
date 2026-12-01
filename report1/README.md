# Report 1: UltraData-Math (synthetic math pre-training corpus)

**Assignment:** Pick a publicly available synthetic text corpus for LLM
pre-training and summarize it (one page).

**Dataset:** [openbmb/UltraData-Math](https://huggingface.co/datasets/openbmb/UltraData-Math)
(card read from revision `refs/pr/27`), Apache-2.0.

## Layout

```
report1/
├── scripts/fetch_samples.py   # pulls samples + metadata via the HF dataset-viewer API
├── data/
│   ├── dataset_info.json      # row counts / bytes / features per config
│   └── samples/               # first 200 rows of each config (JSONL) + MANIFEST.json
└── figures/                   # charts for the report
```

## Reproduce

```bash
uv run python report1/scripts/fetch_samples.py --n 200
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

The samples are the **first** 200 rows of each config, not a random draw, so
they come from the start of shard 0. Use random offsets before drawing
corpus-level conclusions from them.
