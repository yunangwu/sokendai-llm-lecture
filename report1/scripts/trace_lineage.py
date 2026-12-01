"""Trace UltraData-Math L3 / L2 documents back to their predecessors by content.

The released tiers carry no lineage fields (L3: uid+content, L2: content+label,
only L1 keeps Common Crawl provenance), so we match text across one randomly
chosen shard per tier (see data/ultradata-math/lineage_shards.json).

Test 0  ID check      do L3 `uid`s equal L1 Common Crawl `record_id`s?
Test 1  L2 -> L1      exact match on whitespace-normalised text (and a looser
                      alnum-only normalisation)
Test 2  L3 -> L2/L1   fuzzy match: word 5-gram shingles, deterministically
                      down-sampled (hash % MOD == 0), common shingles dropped,
                      best reference doc by shared-shingle count per L3 doc.

Everything is rule-based and CPU-only.

Usage:
  uv run python report1/scripts/trace_lineage.py               # 100k L3 docs
  uv run python report1/scripts/trace_lineage.py --l3-limit 0  # whole shard
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SHARDS = json.loads((ROOT / "data" / "ultradata-math" / "lineage_shards.json").read_text())
OUT = ROOT / "results" / "lineage"

# full-config row counts (data/ultradata-math/dataset_info.json)
N_TOTAL = {"L1": 86_032_552, "L2": 13_707_851, "L3-QA": 27_113_894}

K = 5            # words per shingle
MOD = 8          # keep shingles whose hash % MOD == 0  (~1/8 of them)
MAX_DF = 20      # drop shingles occurring in more than this many reference docs
MIN_SHARED = 3   # need at least this many shared sampled shingles to report a pair

WORD = re.compile(r"\w+", re.UNICODE)
MASK = np.uint64((1 << 64) - 1)
BASE = np.uint64(1_000_003)


# --------------------------------------------------------------------------- io
def load(tier: str, columns: list[str], limit: int = 0) -> dict[str, list]:
    t = pq.read_table(RAW / SHARDS[tier], columns=columns)
    if limit:
        t = t.slice(0, limit)
    return {c: t.column(c).to_pylist() for c in columns}


# ------------------------------------------------------------------- hashing
def norm_ws(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def norm_alnum(t: str) -> str:
    return re.sub(r"[\W_]+", "", t.lower())


def h64(t: str) -> bytes:
    return hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest()


class Shingler:
    """Word K-gram rolling hashes on a shared vocabulary, vectorised with numpy."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.pows = BASE ** np.arange(K - 1, -1, -1, dtype=np.uint64)

    def __call__(self, text: str) -> np.ndarray:
        v = self.vocab
        ids = [v.setdefault(w, len(v) + 1) for w in WORD.findall(text.lower())]
        if len(ids) < K:
            return np.empty(0, dtype=np.uint64)
        a = np.asarray(ids, dtype=np.uint64)
        win = np.lib.stride_tricks.sliding_window_view(a, K)
        with np.errstate(over="ignore"):
            hs = (win * self.pows).sum(axis=1)
            hs = (hs ^ (hs >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9)  # mix
        hs = np.unique(hs)
        return hs[hs % np.uint64(MOD) == 0]


# ---------------------------------------------------------------------- tests
def test0_ids(l1_meta: list[str], l3_uid: list[str]) -> dict:
    raw = [json.loads(m).get("record_id") or "" for m in l1_meta]
    rids = {r.strip("<>").removeprefix("urn:uuid:") for r in raw if r}
    hits = sum(u in rids for u in l3_uid)
    # some dumps (e.g. CC-MAIN-2019-35) ship an empty record_id -> test is uninformative there
    return {"l1_rows": len(raw), "l1_nonempty_record_ids": len(rids),
            "l3_uids_checked": len(l3_uid), "uid_equals_record_id": hits}


def test1_exact(l1: list[str], l2: list[str]) -> dict:
    res = {"n_l1_shard": len(l1), "n_l2_shard": len(l2)}
    # expected matches if L2 were a uniform random subset of L1, shuffled across shards
    res["expected_if_l2_random_subset_of_l1"] = round(len(l1) * len(l2) / N_TOTAL["L1"], 1)
    for name, f in [("ws_normalised", norm_ws), ("alnum_normalised", norm_alnum)]:
        a = {h64(f(t)) for t in l1}
        b = [h64(f(t)) for t in l2]
        res[f"exact_{name}"] = sum(x in a for x in b)
        res[f"dup_rate_within_l2_{name}"] = round(1 - len(set(b)) / len(b), 5)
    return res


def build_index(sh: Shingler, docs: list[str], doc_offset: int, index: dict) -> list[int]:
    sizes = []
    for i, t in enumerate(docs):
        s = sh(t)
        sizes.append(len(s))
        for x in s.tolist():
            index[x].append(doc_offset + i)
    return sizes


def test2_fuzzy(l1: dict, l2: dict, l3: dict) -> tuple[dict, list[dict], np.ndarray]:
    sh = Shingler()
    index: dict[int, list[int]] = defaultdict(list)
    t0 = time.time()
    ref_tier = ["L1"] * len(l1["content"]) + ["L2"] * len(l2["content"])
    ref_text = l1["content"] + l2["content"]
    ref_size = build_index(sh, l1["content"], 0, index)
    ref_size += build_index(sh, l2["content"], len(l1["content"]), index)
    n_before = len(index)
    index = {k: v for k, v in index.items() if len(v) <= MAX_DF}
    print(f"  index: {n_before:,} sampled shingles, {len(index):,} after df<={MAX_DF} "
          f"({time.time() - t0:.0f}s)")

    best_scores = np.zeros(len(l3["content"]), dtype=np.float32)
    pairs = []
    t0 = time.time()
    for i, t in enumerate(l3["content"]):
        s = sh(t)
        if len(s) == 0:
            continue
        c = Counter()
        for x in s.tolist():
            hit = index.get(x)
            if hit:
                c.update(hit)
        if not c:
            continue
        j, shared = c.most_common(1)[0]
        cont = shared / len(s)  # share of the L3 doc's shingles found in the candidate
        best_scores[i] = cont
        if shared >= MIN_SHARED:
            pairs.append({
                "l3_row": i, "l3_uid": l3["uid"][i], "ref_tier": ref_tier[j],
                "ref_row": j if ref_tier[j] == "L1" else j - len(l1["content"]),
                "shared": shared, "l3_shingles": len(s), "ref_shingles": ref_size[j],
                "containment_l3": round(cont, 4),
                "containment_ref": round(shared / max(1, ref_size[j]), 4),
            })
        if (i + 1) % 20000 == 0:
            print(f"  {i + 1:,} L3 docs ({time.time() - t0:.0f}s)")
    return {"index_shingles": len(index)}, pairs, best_scores


# ---------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l3-limit", type=int, default=100_000, help="0 = whole shard")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print("loading shards ...")
    l1 = load("L1", ["content", "meta"])
    l2 = load("L2", ["content", "quality_label"])
    l3 = load("L3-QA", ["uid", "content"], args.l3_limit)
    print(f"  L1 {len(l1['content']):,}  L2 {len(l2['content']):,}  L3-QA {len(l3['content']):,}")

    summary = {"shards": SHARDS, "params": {"K": K, "MOD": MOD, "MAX_DF": MAX_DF,
                                            "MIN_SHARED": MIN_SHARED, "l3_limit": args.l3_limit}}

    print("test 0: ID check ...")
    summary["test0_ids"] = test0_ids(l1["meta"], l3["uid"])
    print(" ", summary["test0_ids"])

    print("test 1: L2 exact match in L1 ...")
    summary["test1_l2_in_l1"] = test1_exact(l1["content"], l2["content"])
    print(" ", summary["test1_l2_in_l1"])

    print("test 2: L3-QA fuzzy match to L1/L2 ...")
    info, pairs, best = test2_fuzzy(l1, l2, l3)
    summary["test2_l3_fuzzy"] = info
    np.save(OUT / "l3_best_containment.npy", best)

    # enrich pairs with L1 provenance / L2 label, write CSV
    for p in pairs:
        if p["ref_tier"] == "L1":
            m = json.loads(l1["meta"][p["ref_row"]])
            p["url"], p["timestamp"] = m.get("url"), m.get("timestamp")
        else:
            p["quality_label"] = l2["quality_label"][p["ref_row"]]
    cols = ["l3_row", "l3_uid", "ref_tier", "ref_row", "shared", "l3_shingles", "ref_shingles",
            "containment_l3", "containment_ref", "url", "timestamp", "quality_label"]
    with (OUT / "l3_candidate_pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(pairs, key=lambda p: -p["containment_l3"]))

    hist, edges = np.histogram(best, bins=20, range=(0, 1))
    summary["test2_l3_fuzzy"]["best_containment_hist"] = {
        "edges": [round(e, 2) for e in edges.tolist()], "counts": hist.tolist()}
    summary["test2_l3_fuzzy"]["n_l3"] = len(best)
    summary["test2_l3_fuzzy"]["pairs_min_shared"] = len(pairs)
    for thr in (0.1, 0.2, 0.3, 0.5):
        sel = [p for p in pairs if p["containment_l3"] >= thr]
        by = Counter(p["ref_tier"] for p in sel)
        summary["test2_l3_fuzzy"][f"matches_at_{thr}"] = dict(by)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["test2_l3_fuzzy"], indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
