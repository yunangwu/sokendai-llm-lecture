"""Print / export L3 <-> source candidate pairs side by side for manual checking.

Usage:
  uv run python report1/scripts/show_lineage_pairs.py --min 0.3 --n 5
  uv run python report1/scripts/show_lineage_pairs.py --min 0 --min-shared 8 --n 10
  uv run python report1/scripts/show_lineage_pairs.py --l3-rows 24224,52749,95717 --md results/lineage/examples.md
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SHARDS = json.loads((ROOT / "data" / "ultradata-math" / "lineage_shards.json").read_text())
PAIRS = ROOT / "results" / "lineage" / "l3_candidate_pairs.csv"


def rows(tier: str, idx: list[int]) -> dict[int, str]:
    if not idx:
        return {}
    t = pq.read_table(RAW / SHARDS[tier], columns=["content"]).column("content")
    return {i: t[i].as_py() for i in idx}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=float, default=0.3)
    ap.add_argument("--max", type=float, default=1.01)
    ap.add_argument("--min-shared", type=int, default=0)
    ap.add_argument("--max-shared", type=int, default=10**9)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--l3-rows", help="comma-separated L3 rows to show (overrides filters)")
    ap.add_argument("--chars", type=int, default=900)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--md", help="also write the pairs to this markdown file (relative to report1/)")
    a = ap.parse_args()

    with PAIRS.open() as f:
        ps = [p for p in csv.DictReader(f)
              if a.min <= float(p["containment_l3"]) < a.max
              and a.min_shared <= int(p["shared"]) <= a.max_shared]
    if a.l3_rows:
        want = a.l3_rows.split(",")
        with PAIRS.open() as f:
            allp = {p["l3_row"]: p for p in csv.DictReader(f)}
        ps = [allp[r] for r in want]
    else:
        random.Random(a.seed).shuffle(ps)
        ps = ps[: a.n]

    l3 = rows("L3-QA", [int(p["l3_row"]) for p in ps])
    ref = {"L1": rows("L1", [int(p["ref_row"]) for p in ps if p["ref_tier"] == "L1"]),
           "L2": rows("L2", [int(p["ref_row"]) for p in ps if p["ref_tier"] == "L2"])}

    md = [f"# L3-QA ↔ source candidate pairs (containment {a.min}–{a.max})\n"]
    for p in ps:
        src = ref[p["ref_tier"]][int(p["ref_row"])]
        head = (f"L3 row {p['l3_row']} ↔ {p['ref_tier']} row {p['ref_row']} | "
                f"containment_l3={p['containment_l3']} shared={p['shared']} "
                f"{p.get('url') or ''} {p.get('timestamp') or ''}").strip()
        print("=" * 100, "\n" + head)
        print("--- SOURCE\n" + src[: a.chars])
        print("--- L3\n" + l3[int(p["l3_row"])][: a.chars])
        md += [f"## {head}\n", "**Source**\n", "```text", src[: a.chars], "```\n",
               "**L3 (QA-Synthetic)**\n", "```text", l3[int(p["l3_row"])][: a.chars], "```\n"]
    if a.md:
        (ROOT / a.md).write_text("\n".join(md))


if __name__ == "__main__":
    main()
