"""Exp B stage 2: re-score number-signature candidates on the *local* window.

The doc-level lexical score is fooled by long compilation docs (a 5,000-word dialogue
contains every common word and every small number). Here each `sig` candidate from the
scan is re-scored only on the doc span that holds the matched numbers, widened by the
question length on both sides:

  local_overlap = share of the item's content words (len >= 3, no stopwords) inside that span

A paraphrase of the item keeps most of its content words *next to* its numbers; a
coincidental match does not. The perturbed items (numbers + answer borrowed from another
item) give the chance distribution of local_overlap.

Writes results/contamination/exp_b_local.csv (re-scored candidates with local_overlap >= 0.5) and
exp_b_review.md (best doc per item above LOCAL_MIN, for hand verdicts).
"""

from __future__ import annotations

import csv
import glob
import json
from collections import Counter, defaultdict

import pyarrow.parquet as pq

from contam_common import (OUT, PERTURBED, TARGETS, all_items, content_words, corpora,
                           num_positions, tokens)

SCAN = OUT / "scan"
SETS = TARGETS + list(PERTURBED)
LOCAL_MIN = 0.7
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


def best_span(pos: list[tuple[int, str]], targets: set[str], k: int) -> tuple[int, int] | None:
    ev = [(i, c) for i, c in pos if c in targets]
    best, cnt, lo = None, defaultdict(int), 0
    for hi in range(len(ev)):
        cnt[ev[hi][1]] += 1
        while len(cnt) >= k:
            if best is None or ev[hi][0] - ev[lo][0] < best[1] - best[0]:
                best = (ev[lo][0], ev[hi][0])
            c = ev[lo][1]
            cnt[c] -= 1
            if not cnt[c]:
                del cnt[c]
            lo += 1
    return best


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="", help="comma-separated corpus names to leave out")
    skip = set(filter(None, ap.parse_args().skip.split(",")))
    items = {it["id"]: (s, it) for s, v in all_items().items() if s in SETS for it in v}
    cs = corpora()
    cand = defaultdict(list)
    for f in sorted(glob.glob(str(SCAN / "*.exp_b.csv"))):
        if f.rsplit("/", 1)[1].split(".")[0] in skip:
            continue
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if r["set"] in SETS and r["route"] in ("sig", "both"):
                    cand[r["corpus"]].append(r)

    out = []
    for name, rows in cand.items():
        col = pq.read_table(cs[name]["path"], columns=["content"]).column("content")
        cur, doc, dpos = None, "", []
        for r in sorted(rows, key=lambda r: int(r["row"])):    # one doc parse per row
            s, it = items[r["item"]]
            if r["row"] != cur:
                cur = r["row"]
                doc = col[int(cur)].as_py() or ""
                dpos = num_positions(doc, small=True)
            q = it["question"]
            qn = {c for _, c in num_positions(q, small=True)}
            sp = best_span(dpos, qn, int(r["need"]))
            if sp is None:
                continue
            lo, hi = max(0, sp[0] - len(q)), sp[1] + len(q)
            cw = content_words(tokens(q))
            local = len(cw & content_words(tokens(doc[lo:hi]))) / max(1, len(cw))
            out.append({**r, "tier": cs[name]["tier"], "local_overlap": round(local, 4),
                        "span_start": lo, "span_end": hi})
        print(f"  {name}: {len(rows):,} candidates", flush=True)

    with (OUT / "exp_b_local.csv").open("w", newline="") as fh:   # only rows that matter (>= 0.5)
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(r for r in out if r["local_overlap"] >= min(THRESHOLDS))

    # real vs chance: distinct items (and docs) above each local-overlap threshold, per tier
    res = {}
    for tier in ("L3", "L2", "L1"):
        res[tier] = {}
        for s in TARGETS:
            p = s + "_perturbed"
            row = {}
            for t in THRESHOLDS:
                real = [r for r in out if r["tier"] == tier and r["set"] == s and r["local_overlap"] >= t]
                ch = [r for r in out if r["tier"] == tier and r["set"] == p and r["local_overlap"] >= t]
                row[str(t)] = {"items": len({r["item"] for r in real}), "pairs": len(real),
                               "chance_items": len({r["item"] for r in ch}), "chance_pairs": len(ch)}
            res[tier][s] = row
    sp = OUT / "summary.json"
    summary = json.loads(sp.read_text()) if sp.exists() else {}
    summary["exp_b_local_overlap"] = {"definition": __doc__.split("\n\n")[1].strip(), "by_tier": res}
    sp.write_text(json.dumps(summary, indent=1))
    print(json.dumps(res, indent=1))

    # review file: best doc per target item above LOCAL_MIN
    best = {}
    for r in out:
        if r["set"] in TARGETS and r["local_overlap"] >= LOCAL_MIN:
            if r["item"] not in best or r["local_overlap"] > best[r["item"]]["local_overlap"]:
                best[r["item"]] = r
    n_docs = Counter(r["item"] for r in out if r["set"] in TARGETS and r["local_overlap"] >= LOCAL_MIN)
    md = [f"# Exp B review: best local match per item (local_overlap >= {LOCAL_MIN})\n"]
    cols = {}
    for it_id, r in sorted(best.items(), key=lambda kv: -kv[1]["local_overlap"]):
        if r["corpus"] not in cols:
            cols[r["corpus"]] = pq.read_table(cs[r["corpus"]]["path"], columns=["content"]).column("content")
        doc = cols[r["corpus"]][int(r["row"])].as_py()
        _, it = items[it_id]
        md += [f"### {it_id} | {r['corpus']} row {r['row']} | local={r['local_overlap']} "
               f"| docs={n_docs[it_id]}\n", "**Benchmark**\n", "~~~~text", it["question"],
               f"answer: {it['answer']}", "~~~~\n", "**Corpus span**\n", "~~~~text",
               doc[int(r["span_start"]):int(r["span_end"])].replace("~~~~", "~~~"), "~~~~\n"]
    (OUT / "exp_b_review.md").write_text("\n".join(md))
    print(f"review items: {len(best)}")


if __name__ == "__main__":
    main()
