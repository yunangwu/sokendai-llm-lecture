"""Aggregate the scan outputs (results/contamination/scan/) into rates + review lists.

Exp A  strong verbatim hits (>= 50 % of an item's n-grams in one doc) per corpus group,
       per million docs with a Wilson 95 % CI, and the share of benchmark items hit
       (targets vs train controls).
Exp B  number-signature candidate counts for targets vs their perturbed (chance) copies
       (doc-level; the local re-scoring is contamination_paraphrase.py).

Writes results/contamination/{summary.json, exp_a_strong.csv}.
"""

from __future__ import annotations

import csv
import glob
import json
import math
from collections import Counter, defaultdict

from scipy.stats import fisher_exact

from contam_common import CONTROLS, OUT, TARGETS, corpora, load_bench, tokens

SCAN = OUT / "scan"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), c + h)


def per_m(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"docs": k, "per_million": round(k / n * 1e6, 1), "ci95": [round(lo * 1e6, 1), round(hi * 1e6, 1)]}


def group(name: str, info: dict) -> str:
    return info["config"]


def main() -> None:
    cs = corpora()
    stats = {n: json.loads((SCAN / f"{n}.stats.json").read_text()) for n in cs}
    groups = defaultdict(list)
    for n, info in cs.items():
        groups[group(n, info)].append(n)
    groups["L3 (all sampled)"] = [n for n, i in cs.items() if i["tier"] == "L3"]
    n_items = {s: len(load_bench(s)) for s in TARGETS + CONTROLS}

    # ------------------------------------------------------------- Exp A
    strong_rows = []
    for f in sorted(glob.glob(str(SCAN / "*.exp_a.csv"))):
        with open(f) as fh:
            strong_rows += [r for r in csv.DictReader(fh) if float(r["coverage"]) >= 0.5]
    with (OUT / "exp_a_strong.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(strong_rows[0].keys()) if strong_rows else ["corpus"])
        w.writeheader(); w.writerows(strong_rows)

    exp_a = {}
    for g, names in groups.items():
        docs = sum(stats[n]["docs"] for n in names)
        row = {"docs": docs}
        for s in TARGETS + CONTROLS:
            for field in ("question", "solution"):
                k = sum(stats[n]["a_strong_docs"].get(f"{s}/{field}", 0) for n in names)
                row[f"{s}/{field}"] = per_m(k, docs)
            hit_items = {r["item"] for r in strong_rows if r["corpus"] in names and r["set"] == s
                         and r["field"] == "question"}
            row[f"{s}/items_hit"] = {"items": len(hit_items), "of": n_items[s],
                                     "share_pct": round(100 * len(hit_items) / n_items[s], 3)}
        exp_a[g] = row

    # test vs train per tier, long items only (13-gram matching; 8-gram hits on short items
    # are mostly generic phrasing like "the number of ways to arrange the letters of the word")
    long_items = {s: {it["id"] for it in load_bench(s) if len(tokens(it["question"])) >= 20}
                  for s in TARGETS + CONTROLS}
    tvt = {}
    for tier in ("L3", "L2", "L1"):
        names = [n for n, i in cs.items() if i["tier"] == tier]
        hit = {s: {r["item"] for r in strong_rows if r["corpus"] in names and r["set"] == s
                   and r["field"] == "question" and r["item"] in long_items[s]}
               for s in TARGETS + CONTROLS}
        tvt[tier] = {"docs": sum(stats[n]["docs"] for n in names)}
        for test, train in zip(TARGETS, CONTROLS):
            a_, b_ = len(hit[test]), len(long_items[test])
            c_, d_ = len(hit[train]), len(long_items[train])
            _, p = fisher_exact([[a_, b_ - a_], [c_, d_ - c_]])
            tvt[tier][f"{test}_vs_{train}"] = {
                "test_items_hit": a_, "test_long_items": b_, "test_rate_pct": round(100 * a_ / b_, 2),
                "train_items_hit": c_, "train_long_items": d_, "train_rate_pct": round(100 * c_ / d_, 2),
                "expected_test_hits_at_train_rate": round(b_ * c_ / d_, 1),
                "fisher_p": float(f"{p:.3g}"), "test_items": sorted(hit[test])}

    # ------------------------------------------------------------- Exp B
    exp_b = {}
    sig_by = defaultdict(Counter)            # group -> set -> docs (sig route)
    for f in sorted(glob.glob(str(SCAN / "*.exp_b.csv"))):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if r["route"] in ("sig", "both"):
                    for g, names in groups.items():
                        if r["corpus"] in names:
                            sig_by[g][r["set"]] += 1
    for g, names in groups.items():
        docs = sum(stats[n]["docs"] for n in names)
        exp_b[g] = {"docs": docs}
        for s in TARGETS:
            real, chance = sig_by[g][s], sig_by[g][s + "_perturbed"]
            exp_b[g][s] = {"sig_pairs": real, "sig_pairs_perturbed": chance,
                           "ratio_real_to_chance": round(real / chance, 2) if chance else None}
        for s in CONTROLS:
            exp_b[g][s] = {"sig_pairs": sig_by[g][s]}

    summary = {"corpora": {n: {"docs": stats[n]["docs"], **cs[n]} for n in cs},
               "exp_a_strong_verbatim": exp_a, "exp_a_test_vs_train_long_items": tvt,
               "exp_b_signature": exp_b}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for g, r in exp_a.items():
        print(f"{g:32s} docs={r['docs']:>9,}  " + "  ".join(
            f"{s}:{r[f'{s}/question']['docs']}d/{r[f'{s}/items_hit']['items']}i" for s in TARGETS + CONTROLS))
    print(json.dumps(tvt, indent=1))
    for g, r in exp_b.items():
        print(f"{g:32s} " + "  ".join(f"{s}: {r[s]['sig_pairs']} vs chance {r[s]['sig_pairs_perturbed']}"
                                      for s in TARGETS))


if __name__ == "__main__":
    main()
