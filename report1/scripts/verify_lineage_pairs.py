"""Second-stage check for L3 <-> source candidate pairs from trace_lineage.py.

Word 5-gram overlap mostly finds *topically* similar pages: the L3 QA generator
usually writes a new problem, so lexical overlap alone cannot prove lineage.
A problem that was actually carried over from its source keeps its specific
numbers (e.g. "0.350 m radius", "200 revolutions"), so we additionally require
the L3 doc's distinctive numbers to appear in the source.

  distinctive number = any numeric literal except bare 0-10
  num_containment    = |nums(L3) ∩ nums(src)| / |nums(L3)|

Classes:
  derived   >= max(4, half) of the L3 doc's distinctive numbers occur in the
            source inside one window no longer than 2*len(L3)+500 chars
            (a carried-over problem keeps its numbers together)
  topical   everything else (same subject matter, no evidence of copying)

Null baseline: the same rule applied to each L3 doc paired with a random
reference doc of the same tier and similar length estimates false positives.

Writes results/lineage/l3_pairs_verified.csv and adds counts to summary.json.
"""

from __future__ import annotations

import bisect
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SHARDS = json.loads((ROOT / "data" / "ultradata-math" / "lineage_shards.json").read_text())
OUT = ROOT / "results" / "lineage"

NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
MIN_NUM_SHARED = 4


def canon(m: str) -> str:
    return m.rstrip("0").rstrip(".") if "." in m else (m.lstrip("0") or "0")


def num_positions(t: str) -> list[tuple[int, str]]:
    out = []
    for m in NUM.finditer(t):
        c = canon(m.group())
        if not (c.isdigit() and int(c) <= 10):
            out.append((m.start(), c))
    return out


def nums(t: str) -> set[str]:
    return {c for _, c in num_positions(t)}


def min_window(src_pos: list[tuple[int, str]], targets: set[str], k: int) -> int | None:
    """Shortest source span containing >= k distinct numbers from `targets`."""
    ev = [(i, c) for i, c in src_pos if c in targets]
    best, cnt, lo = None, defaultdict(int), 0
    for hi in range(len(ev)):
        cnt[ev[hi][1]] += 1
        while len(cnt) >= k:
            span = ev[hi][0] - ev[lo][0]
            best = span if best is None or span < best else best
            c = ev[lo][1]
            cnt[c] -= 1
            if not cnt[c]:
                del cnt[c]
            lo += 1
    return best


def judge(l3_text: str, src_text: str) -> dict:
    a = nums(l3_text)
    sp = num_positions(src_text)
    shared = a & {c for _, c in sp}
    k = max(MIN_NUM_SHARED, (len(a) + 1) // 2)
    win = min_window(sp, a, k) if len(shared) >= k else None
    derived = win is not None and win <= 2 * len(l3_text) + 500
    return {"l3_numbers": len(a), "shared_numbers": len(shared),
            "num_containment": round(len(shared) / len(a), 4) if a else 0.0,
            "window_chars": win if win is not None else "", "class": "derived" if derived else "topical"}


def column(tier: str) -> list[str]:
    return pq.read_table(RAW / SHARDS[tier], columns=["content"]).column("content").to_pylist()


def main() -> None:
    with (OUT / "l3_candidate_pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    l3, src = column("L3-QA"), {"L1": column("L1"), "L2": column("L2")}

    for p in pairs:
        p.update(judge(l3[int(p["l3_row"])], src[p["ref_tier"]][int(p["ref_row"])]))

    # null baseline: same L3 doc vs a random same-tier doc of similar length
    rng = random.Random(0)
    by_len = {t: sorted((len(x), i) for i, x in enumerate(v)) for t, v in src.items()}
    null = Counter()
    for p in pairs:
        t, j = p["ref_tier"], int(p["ref_row"])
        arr = by_len[t]
        k = bisect.bisect_left(arr, (len(src[t][j]), j))
        lo, hi = max(0, k - 200), min(len(arr), k + 200)
        r = arr[rng.randrange(lo, hi)][1]
        null[judge(l3[int(p["l3_row"])], src[t][r])["class"]] += 1

    cols = list(pairs[0].keys())
    with (OUT / "l3_pairs_verified.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(pairs, key=lambda p: (p["class"] != "derived", -p["num_containment"])))

    summary = json.loads((OUT / "summary.json").read_text())
    n_l3 = summary["test2_l3_fuzzy"]["n_l3"]
    der = [p for p in pairs if p["class"] == "derived"]
    res = {
        "rule": f">=max({MIN_NUM_SHARED}, half) of L3 numbers within 2*len(L3)+500 chars of source",
        "candidates": len(pairs),
        "derived": len(der),
        "derived_by_tier": dict(Counter(p["ref_tier"] for p in der)),
        "null_baseline_derived": null["derived"],
        "derived_by_shared_shingles": dict(sorted(Counter(min(int(p["shared"]), 10) for p in der).items())),
    }
    # extrapolation: share of L3-QA docs whose verbatim-carried source sits in L2 overall
    n_l2_shard = summary["test1_l2_in_l1"]["n_l2_shard"]
    rate = res["derived_by_tier"].get("L2", 0) / n_l3
    res["l3_rate_derived_from_this_l2_shard"] = round(rate, 6)
    res["extrapolated_share_of_l3qa_verbatim_from_l2"] = round(rate * 13_707_851 / n_l2_shard, 4)
    summary["test2b_number_check"] = res
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
