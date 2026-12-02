# Replicating the verbatim-contamination result

This page shows how to reproduce the following claim:

> A problem counts as matched when at least 50% of its word 13-grams (8-grams for problems under
> 20 words) appear in a single document. In a sample of about 4.7% of L3 (3.8M docs), no GSM8K
> test problems match, and only 7 of the 500 MATH500 problems do. Inspecting the matched
> documents (with LLM assistance) shows that only 3 of the 7 are real leaks; the other 4 share
> only generic phrasing.

"4.7%" is 3,800,095 of the 81,446,050 docs in the four L3 configs
(`data/ultradata-math/dataset_info.json`), from 9 of the 200 L3 shards.

**Requirements:** CPU only (no GPU, no API), about 6 GB of disk, and about 15–30 minutes on a
10-core laptop. The longest step is scanning the L1 and L2 shards.

## Matching rule

The rule is implemented in [`scripts/contamination_scan.py`](../../scripts/contamination_scan.py)
and [`scripts/contam_common.py`](../../scripts/contam_common.py).

- **Tokens:** text is lowercased and split into `\w+` word tokens. Numbers are kept, and LaTeX
  commands become words (`\frac` → `frac`).
- **n-gram size:** each benchmark question is cut into word 13-grams. Questions shorter than
  20 tokens use 8-grams.
- **Boilerplate filter:** an n-gram that occurs in more than one problem of the same benchmark
  is dropped as common phrasing.
- **Match:** a problem *matches* a document when **at least 50%** of its n-grams appear in that
  document (`coverage >= 0.5`).
- **Review:** every MATH500 / GSM8K-test match was then reviewed with an LLM agent
  (Claude Opus 5.5), which read each matched document and assigned a verdict
  ([`manual_labels.csv`](manual_labels.csv)).

## Data

| What | Source |
|---|---|
| GSM8K test (1,319) | `openai/gsm8k`, config `main`, split `test` |
| MATH500 (500) | `HuggingFaceH4/MATH-500`, `test.jsonl` |
| Controls | GSM8K train (`openai/gsm8k`) and MATH train (`EleutherAI/hendrycks_math`). These are needed by the summary script. |
| L3 sample | 9 of the 200 parquet shards of [`openbmb/UltraData-Math`](https://huggingface.co/datasets/openbmb/UltraData-Math) L3, 3,800,095 docs |
| L2 / L1 | one shard each, used as baselines |

The 9 L3 shards are listed in
[`data/ultradata-math/contamination_shards.json`](../../data/ultradata-math/contamination_shards.json)
and [`data/ultradata-math/lineage_shards.json`](../../data/ultradata-math/lineage_shards.json):

- 2 random shards per L3 config, chosen with `random.Random(0)`
- plus `QA-Synthetic` part 0002

## Steps

Run every command from the repository root. Python ≥ 3.12, [uv](https://docs.astral.sh/uv/), and
the Hugging Face CLI (`hf`, from `pip install -U huggingface_hub`) are needed.

**1. Install the dependencies.**

```bash
uv sync
```

**2. Download the benchmarks.** This writes `report1/data/benchmarks/*.jsonl`.

```bash
uv run python report1/scripts/fetch_benchmarks.py
```

This script also rewrites `contamination_shards.json`. Because the seed is fixed, it rewrites the
same shard list.

**3. Download the 11 corpus shards (~5.9 GB).**

```bash
hf download openbmb/UltraData-Math --repo-type dataset --local-dir report1/data/raw \
  $(python3 -c 'import json;print(*json.load(open("report1/data/ultradata-math/lineage_shards.json")).values(), *json.load(open("report1/data/ultradata-math/contamination_shards.json")).values())')
```

**4. Scan and summarize.** The scan writes `report1/results/contamination/scan/`. The summary
writes `exp_a_strong.csv` and `summary.json`.

```bash
cd report1/scripts && uv run python contamination_scan.py && uv run python contamination_summarize.py
```

`--procs N` sets the number of worker processes (default 10).

**5. Count the matched problems in L3.**

```bash
cd ../.. && python3 - <<'EOF'
import csv
rows = list(csv.DictReader(open("report1/results/contamination/exp_a_strong.csv")))
l3 = [r for r in rows if r["corpus"].startswith("L3") and r["field"] == "question"]
for s in ("gsm8k_test", "math500"):
    items = sorted({r["item"] for r in l3 if r["set"] == s})
    print(f"{s}: {len(items)} problems matched", items)
EOF
```

Expected output:

```
gsm8k_test: 0 problems matched []
math500: 7 problems matched ['math500_115', 'math500_121', 'math500_270', 'math500_345', 'math500_53', 'math500_74', 'math500_77']
```

The document count, 3,800,095 L3 docs, is in `summary.json` under
`exp_a_test_vs_train_long_items.L3.docs`.

## From 7 matches to 3

The rule flags 7 MATH500 problems. Reading the matched documents (corpus/row pairs in
`exp_a_strong.csv`) with an LLM agent (Claude Opus 5.5) shows that 4 of them are false matches. They are short problems that share
only generic 8-gram phrasing.

| Problem | Verdict | Matched document |
|---|---|---|
| #345 | **real**: asked word for word inside a dialogue | `L3-Conversation-Synthetic-0002`, row 56029 |
| #270 | **real**: reproduces the problem's source (2007 AMC 12A P1) with $20 replaced by x | `L3-Multi-Style-Synthetic-0016`, row 116069 |
| #121 | **real**: x/2 + x/3 = 5 as an exercise (a common textbook equation) | `L3-Textbook-Exercise-Synthetic-0025`, row 399520 |
| #115 | false: shares only "the number of ways to arrange the letters of the word"; ELLIPSE never appears | 50 docs |
| #77 | false: generic 8-grams; 2^8 = 4^x is absent | `L3-Conversation-Synthetic-0002`, row 202601 |
| #74 | false: a different trig identity | 8 docs |
| #53 | false: arcsin(1/2) instead of arcsin(−1/2) | `L3-Textbook-Exercise-Synthetic-0025`, row 393765 |

To read a matched document yourself (example: #345):

```bash
uv run python -c "import pyarrow.parquet as pq; t=pq.read_table('report1/data/raw/data/UltraData-Math-L3/Conversation-Synthetic/UltraData-Math-L3-Conversation-Synthetic-part-0002-of-50.parquet', columns=['content']); print(t.column('content')[56029])"
```

The full experiment, including paraphrase detection, the train-vs-test comparison and format
alignment, is described in [README.md](README.md).
