"""Fetch small, reproducible samples of openbmb/UltraData-Math.

The full dataset is hundreds of GB (L3 alone is ~122 GB of parquet), so instead
of downloading shards we pull rows through the Hugging Face dataset-viewer API:

  https://datasets-server.huggingface.co/rows

Outputs (relative to report1/):
  data/dataset_info.json             viewer metadata (row counts, bytes, features)
  data/samples/<config>.jsonl        first N rows of each config, one JSON per line
  data/samples/MANIFEST.json         what was fetched, from where, and when

Usage:
  uv run python report1/scripts/fetch_samples.py            # default 200 rows/config
  uv run python report1/scripts/fetch_samples.py --n 500
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DATASET = "openbmb/UltraData-Math"
API = "https://datasets-server.huggingface.co"
PAGE = 100  # max page size allowed by the /rows endpoint

CONFIGS = [
    # L3: synthetic / refined (the focus of HW1)
    "UltraData-Math-L3-QA-Synthetic",
    "UltraData-Math-L3-Conversation-Synthetic",
    "UltraData-Math-L3-Multi-Style-Synthetic",
    "UltraData-Math-L3-Textbook-Exercise-Synthetic",
    # L1 / L2: filtered / selected web text, kept for comparison
    "UltraData-Math-L2-preview",
    "UltraData-Math-L1",
]

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SAMPLES = DATA / "samples"


def get_json(path: str, **params) -> dict:
    url = f"{API}/{path}?" + urllib.parse.urlencode({"dataset": DATASET, **params})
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


def fetch_config(config: str, n: int) -> dict:
    out = SAMPLES / f"{config}.jsonl"
    rows, truncated = [], 0
    for offset in range(0, n, PAGE):
        page = get_json("rows", config=config, split="train",
                        offset=offset, length=min(PAGE, n - offset))
        for r in page["rows"]:
            if r.get("truncated_cells"):
                truncated += 1
            rows.append({"row_idx": r["row_idx"], **r["row"]})
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  {config}: {len(rows)} rows -> {out.relative_to(ROOT)} (truncated rows: {truncated})")
    return {"config": config, "rows": len(rows), "offset_start": 0,
            "truncated_rows": truncated, "file": str(out.relative_to(ROOT))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="rows per config")
    args = ap.parse_args()

    SAMPLES.mkdir(parents=True, exist_ok=True)

    print("fetching dataset info ...")
    info = get_json("info")
    (DATA / "dataset_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))

    print(f"fetching {args.n} rows per config ...")
    entries = [fetch_config(c, args.n) for c in CONFIGS]

    manifest = {
        "dataset": DATASET,
        "source": f"{API}/rows (split=train, first N rows)",
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_per_config": args.n,
        "configs": entries,
    }
    (SAMPLES / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print("done.")


if __name__ == "__main__":
    main()
