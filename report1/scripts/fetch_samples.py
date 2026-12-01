"""Fetch small, reproducible samples of Hugging Face datasets for report1.

Full corpora are hundreds of GB, so instead of downloading parquet shards we
pull rows through the Hugging Face dataset-viewer API:

  https://datasets-server.huggingface.co/rows

Outputs (relative to report1/), one folder per dataset slug:
  data/<slug>/dataset_info.json       viewer metadata (row counts, bytes, features)
  data/<slug>/samples/<config>.jsonl  sampled rows, one JSON object per line
  data/<slug>/samples/MANIFEST.json   what was fetched, how, and when

Sampling modes:
  head    first N rows of each config (cheap, but only covers the start of shard 0)
  random  N rows drawn as small contiguous blocks at seeded random offsets over
          the rows the viewer has indexed (reproducible with --seed)

Usage:
  uv run python report1/scripts/fetch_samples.py --dataset ultradata-math --sample head --n 200
  uv run python report1/scripts/fetch_samples.py --dataset synth --sample random --n 200 --seed 0
  uv run python report1/scripts/fetch_samples.py --dataset synth --n 200 \
      --where "\"exercise\"='math exercise'" --tag math-exercise
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://datasets-server.huggingface.co"
PAGE = 100   # max page size allowed by the /rows endpoint
BLOCK = 10   # rows per random block (smaller = closer to i.i.d., more requests)

DATASETS = {
    "ultradata-math": {
        "hf_id": "openbmb/UltraData-Math",
        "configs": [
            # L3: synthetic / refined
            "UltraData-Math-L3-QA-Synthetic",
            "UltraData-Math-L3-Conversation-Synthetic",
            "UltraData-Math-L3-Multi-Style-Synthetic",
            "UltraData-Math-L3-Textbook-Exercise-Synthetic",
            # L1 / L2: filtered / selected web text, for comparison
            "UltraData-Math-L2-preview",
            "UltraData-Math-L1",
        ],
    },
    "synth": {
        "hf_id": "PleIAs/SYNTH",
        "configs": ["default"],
    },
    "megamath-web-pro-max": {
        "hf_id": "OctoThinker/MegaMath-Web-Pro-Max",
        "configs": ["default"],
    },
}

ROOT = Path(__file__).resolve().parents[1]


def get_json(path: str, **params) -> dict:
    url = f"{API}/{path}?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "report1-sampler"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # network hiccups / 5xx / rate limits
            wait = 2 ** attempt
            print(f"  retry {attempt + 1} after {wait}s: {e}")
            time.sleep(wait)
    raise RuntimeError(f"failed: {url}")


def fetch_rows(hf_id: str, config: str, offset: int, length: int,
               where: str | None = None) -> list[dict]:
    if where:  # /filter takes a SQL-like WHERE clause, e.g. "exercise"='math mcq'
        page = get_json("filter", dataset=hf_id, config=config, split="train",
                        where=where, offset=offset, length=length)
    else:
        page = get_json("rows", dataset=hf_id, config=config, split="train",
                        offset=offset, length=length)
    return page["rows"]


def count_filtered(hf_id: str, config: str, where: str) -> int:
    page = get_json("filter", dataset=hf_id, config=config, split="train",
                    where=where, offset=0, length=1)
    return page["num_rows_total"]


def fetch_config(hf_id: str, config: str, n: int, mode: str, seed: int,
                 n_indexed: int, out_dir: Path, where: str | None = None,
                 tag: str | None = None) -> dict:
    raw: list[dict] = []
    if mode == "head":
        for offset in range(0, n, PAGE):
            raw += fetch_rows(hf_id, config, offset, min(PAGE, n - offset), where)
    else:
        rng = random.Random(f"{seed}:{config}:{where or ''}")
        n_blocks = -(-n // BLOCK)
        starts = sorted(rng.sample(range(0, n_indexed - BLOCK, BLOCK), n_blocks))
        for s in starts:
            raw += fetch_rows(hf_id, config, s, BLOCK, where)
        raw = raw[:n]

    truncated = sum(bool(r.get("truncated_cells")) for r in raw)
    out = out_dir / f"{config}{'.' + tag if tag else ''}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in raw:
            f.write(json.dumps({"row_idx": r["row_idx"], **r["row"]}, ensure_ascii=False) + "\n")
    print(f"  {config}: {len(raw)} rows -> {out.relative_to(ROOT)} (truncated rows: {truncated})")
    return {"config": config, "where": where, "rows": len(raw),
            "rows_indexed_by_viewer": n_indexed,
            "truncated_rows": truncated, "file": str(out.relative_to(ROOT))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--n", type=int, default=200, help="rows per config")
    ap.add_argument("--sample", choices=["head", "random"], default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--where", help="viewer /filter clause, e.g. \"exercise\"='math mcq'")
    ap.add_argument("--tag", help="filename suffix for a filtered sample, e.g. math-mcq")
    args = ap.parse_args()

    spec = DATASETS[args.dataset]
    hf_id = spec["hf_id"]
    base = ROOT / "data" / args.dataset
    samples = base / "samples"
    samples.mkdir(parents=True, exist_ok=True)

    print(f"[{hf_id}] fetching dataset info ...")
    info = get_json("info", dataset=hf_id)
    (base / "dataset_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    if info.get("partial"):
        print("  note: viewer has only indexed part of this dataset; sampling from that part")

    print(f"fetching {args.n} rows per config ({args.sample}) ...")
    entries = []
    for c in spec["configs"]:
        if args.where:
            n_indexed = count_filtered(hf_id, c, args.where)
        else:
            n_indexed = info["dataset_info"][c]["splits"]["train"]["num_examples"]
        entries.append(fetch_config(hf_id, c, args.n, args.sample, args.seed, n_indexed,
                                    samples, args.where, args.tag))

    manifest = {
        "dataset": hf_id,
        "source": f"{API}/rows (split=train)",
        "sample_mode": args.sample,
        "block_size": BLOCK if args.sample == "random" else None,
        "seed": args.seed if args.sample == "random" else None,
        "viewer_partial": bool(info.get("partial")),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_per_config": args.n,
        "configs": entries,
    }
    name = f"MANIFEST{'.' + args.tag if args.tag else ''}.json"
    (samples / name).write_text(json.dumps(manifest, indent=2))
    print("done.")


if __name__ == "__main__":
    main()
