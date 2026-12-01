"""One pass over every corpus shard for Exp A (verbatim n-grams) and Exp B (paraphrase candidates).

Exp A  word 13-gram overlap with benchmark questions and solutions (8-grams for
       questions shorter than 20 tokens). An n-gram that occurs in >1 item of the same
       benchmark set is dropped as boilerplate. Per (doc, item, field):
         matched = distinct item n-grams found in the doc, coverage = matched / total.
Exp B  candidate retrieval, two routes:
         sig  doc holds all n numbers of the question (n-1 if n > 4; small ones included,
              n >= 2) inside one window <= 1.5*len(question)+300 chars, AND the gold
              answer, AND lexical score >= SIG_LEX (shares some rare words)
         lex  idf-weighted share of the item's content words present in the doc >= LEX_MIN
       Perturbed copies of the targets (numbers + answer borrowed from another item) run
       through `sig` to measure its chance rate.

Writes results/contamination/scan/<corpus>.{exp_a.csv,exp_b.csv,stats.json}.

  uv run python report1/scripts/contamination_scan.py [--limit N] [--only NAME,...]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from contam_common import (CONTROLS, OUT, PERTURBED, TARGETS, all_items, answer_in_doc,
                           bucket, content_words, corpora, deterministic_hash, min_window,
                           ngram_hashes, num_positions, tokens, MASK_BITS)

SCAN = OUT / "scan"
NB = 1 << MASK_BITS
LEX_MIN = 0.6          # lexical route threshold
SIG_LEX = 0.25         # minimum lexical score for the number-signature route
LEX_MAX_DF = 0.02      # words in more than 2 % of sample docs carry no retrieval weight
IDF_SAMPLE = 20_000    # docs per corpus used to estimate document frequencies
BATCH = 4096

G: dict = {}           # per-worker index


# ------------------------------------------------------------------ indexes
def build_index(df: np.ndarray, n_df_docs: int) -> None:
    sets = all_items()
    items = [(s, i, it) for s in TARGETS + CONTROLS + list(PERTURBED) for i, it in enumerate(sets[s])]
    G["items"] = items

    # Exp A: n-gram -> [(item_gid, field)]
    owner: dict[int, list] = defaultdict(list)
    total: dict[tuple, int] = {}
    kind: dict[tuple, int] = {}
    for s in TARGETS + CONTROLS:
        per_set: dict[int, list] = defaultdict(list)
        for g, (s2, _, it) in enumerate(items):
            if s2 != s:
                continue
            for field in ("question", "solution"):
                toks = tokens(it[field])
                k = 8 if field == "question" and len(toks) < 20 else 13
                kind[(g, field)] = k
                for h in ngram_hashes(toks, k).tolist():
                    per_set[h].append((g, field))
        for h, own in per_set.items():
            if len(own) == 1:                       # drop boilerplate shared by >1 item
                owner[h].append(own[0])
                total[own[0]] = total.get(own[0], 0) + 1
    G["a_keys"] = np.array(sorted(owner), dtype=np.uint64)
    G["a_owner"], G["a_total"], G["a_k"] = owner, total, kind

    # Exp B sig: the question's numbers (small ones included) and how many must match
    need, qnums, qlen = [], [], []
    for g, (_, _, it) in enumerate(items):
        ns = {c for _, c in num_positions(it["question"], small=True)}
        qnums.append(ns)
        qlen.append(len(it["question"]))
        need.append((len(ns) if len(ns) <= 4 else len(ns) - 1) if len(ns) >= 2 else 10 ** 9)
    G["need"], G["qnums"], G["qlen"] = need, qnums, qlen

    # Exp B lex: item x word-bucket idf weights over the item's rare words (row sums to 1)
    idf = np.log((n_df_docs + 1) / (df + 1)).astype(np.float32)
    rare = df / n_df_docs < LEX_MAX_DF
    rows, cols, vals = [], [], []
    lex_ok = np.zeros(len(items), bool)
    for g, (s, _, it) in enumerate(items):
        b = np.array(sorted({bucket(w) for w in content_words(tokens(it["question"]))}), dtype=np.int64)
        keep = rare[b] if len(b) else np.zeros(0, bool)
        if keep.sum() < 3:                      # too few rare words to score on
            continue
        w = idf[b[keep]] / idf[b[keep]].sum()   # verbatim copy scores 1.0
        rows += [g] * int(keep.sum()); cols += b[keep].tolist(); vals += w.tolist()
        lex_ok[g] = True
    G["W"] = sparse.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(items), NB)).T.tocsr()
    # the lexical-only route additionally needs >= 5 rare words (3 generic terms match anything)
    n_rare = np.diff(G["W"].T.tocsr().indptr)
    G["lex_route"] = lex_ok & (n_rare >= 5) & np.array([s in TARGETS + CONTROLS for s, _, _ in items])


def doc_matrix(bucket_lists: list[list[int]]) -> sparse.csr_matrix:
    indptr = np.cumsum([0] + [len(b) for b in bucket_lists])
    idx = np.fromiter((x for b in bucket_lists for x in b), dtype=np.int64, count=int(indptr[-1]))
    return sparse.csr_matrix((np.ones(len(idx), np.float32), idx, indptr), shape=(len(bucket_lists), NB))


# --------------------------------------------------------------------- scan
def scan(name: str, path: str, limit: int) -> dict:
    items, owner, total, a_keys = G["items"], G["a_owner"], G["a_total"], G["a_keys"]
    fa = (SCAN / f"{name}.exp_a.csv").open("w", newline="")
    fb = (SCAN / f"{name}.exp_b.csv").open("w", newline="")
    wa = csv.writer(fa); wb = csv.writer(fb)
    wa.writerow(["corpus", "row", "set", "item", "field", "k", "matched", "total", "coverage"])
    wb.writerow(["corpus", "row", "set", "item", "route", "num_hits", "need", "answer_ok",
                 "window", "lex_score", "doc_chars"])
    st = {"docs": 0, "chars": 0, "a_touch_docs": Counter(), "a_strong_docs": Counter(),
          "b_sig_docs": Counter(), "b_lex_docs": Counter()}
    t0, row0 = time.time(), 0
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=BATCH, columns=["content"]):
        texts = batch.column(0).to_pylist()
        if limit and row0 >= limit:
            break
        if limit:
            texts = texts[: limit - row0]
        npos, dnums, wbk = [], [], []
        for r, t in enumerate(texts):
            t = t or ""
            toks = tokens(t)
            st["docs"] += 1; st["chars"] += len(t)
            # ---- Exp A
            h = np.concatenate([ngram_hashes(toks, 13), ngram_hashes(toks, 8)])
            if len(h) and len(a_keys):
                p = np.searchsorted(a_keys, h).clip(max=len(a_keys) - 1)
                hit = h[a_keys[p] == h]
                if len(hit):
                    c = Counter(o for x in hit.tolist() for o in owner[x])
                    touched, strong = set(), set()
                    for (g, field), m in c.items():
                        s = items[g][0]
                        cov = m / total[(g, field)]
                        touched.add((s, field))
                        if cov >= 0.5:
                            strong.add((s, field))
                        if m >= 2 or cov >= 0.5:
                            wa.writerow([name, row0 + r, s, items[g][2]["id"], field,
                                         G["a_k"][(g, field)], m, total[(g, field)], round(cov, 4)])
                    for x in touched:
                        st["a_touch_docs"]["/".join(x)] += 1
                    for x in strong:
                        st["a_strong_docs"]["/".join(x)] += 1
            # ---- Exp B inputs
            pos = num_positions(t, small=True)
            npos.append(pos)
            dnums.append({c for _, c in pos})
            wbk.append(sorted({bucket(w) for w in content_words(toks)}))

        # candidates: lexical score >= SIG_LEX, then the number signature / lexical route
        cw = (doc_matrix(wbk) @ G["W"]).tocoo()
        m = cw.data >= SIG_LEX
        for d, g, lexv in zip(cw.row[m].tolist(), cw.col[m].tolist(), cw.data[m].tolist()):
            s, _, it = items[g]
            t = texts[d] or ""
            hits = len(G["qnums"][g] & dnums[d])
            sig = False
            if hits >= G["need"][g] and answer_in_doc(it["answer"], dnums[d], t):
                win = min_window(npos[d], G["qnums"][g], G["need"][g])
                sig = win is not None and win <= 1.5 * G["qlen"][g] + 300
            lex = lexv >= LEX_MIN and G["lex_route"][g]
            if not (sig or lex):
                continue
            ans = answer_in_doc(it["answer"], dnums[d], t)
            win = min_window(npos[d], G["qnums"][g], min(G["need"][g], hits)) if hits >= 2 else None
            route = "both" if sig and lex else "sig" if sig else "lex"
            if sig:
                st["b_sig_docs"][s] += 1
            if lex:
                st["b_lex_docs"][s] += 1
            wb.writerow([name, row0 + d, s, it["id"], route, hits,
                         G["need"][g] if G["need"][g] < 10 ** 9 else "", int(ans),
                         "" if win is None else win, round(lexv, 4), len(t)])
        row0 += len(texts)
        if row0 % (BATCH * 25) < BATCH:
            print(f"  [{name}] {row0:,} docs {time.time() - t0:.0f}s", flush=True)
    fa.close(); fb.close()
    st["seconds"] = round(time.time() - t0)
    st = {k: dict(v) if isinstance(v, Counter) else v for k, v in st.items()}
    (SCAN / f"{name}.stats.json").write_text(json.dumps(st, indent=1))
    print(f"  [{name}] done {st['docs']:,} docs in {st['seconds']}s", flush=True)
    return st


def init(df_path: str, n_df: int) -> None:
    build_index(np.load(df_path), n_df)


def job(args: tuple) -> tuple[str, dict]:
    name, path, limit = args
    return name, scan(name, path, limit)


def doc_freq(cs: dict) -> tuple[np.ndarray, int]:
    df, n = np.zeros(NB, np.int64), 0
    for c in cs.values():
        t = pq.ParquetFile(c["path"]).read_row_group(0, columns=["content"]).column(0)
        for x in t.slice(0, IDF_SAMPLE).to_pylist():
            df[list({bucket(w) for w in content_words(tokens(x or ""))})] += 1
            n += 1
    return df, n


def main() -> None:
    deterministic_hash()
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="docs per corpus (0 = all)")
    ap.add_argument("--only", help="comma-separated corpus names")
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    SCAN.mkdir(parents=True, exist_ok=True)
    cs = corpora()
    if a.only:
        cs = {k: v for k, v in cs.items() if k in a.only.split(",")}

    df_path = OUT / "scan" / "doc_freq.npy"
    meta_path = OUT / "scan" / "doc_freq.json"
    if not df_path.exists():
        print("document frequencies ...", flush=True)
        df, n = doc_freq(corpora())
        np.save(df_path, df)
        meta_path.write_text(json.dumps({"docs": n, "per_corpus": IDF_SAMPLE}))
    n_df = json.loads(meta_path.read_text())["docs"]

    jobs = sorted(((k, v["path"], a.limit) for k, v in cs.items()),
                  key=lambda j: -pq.ParquetFile(j[1]).metadata.num_rows)
    with Pool(min(a.procs, len(jobs)), initializer=init, initargs=(str(df_path), n_df)) as pool:
        for name, st in pool.imap_unordered(job, jobs):
            pass
    print("done")


if __name__ == "__main__":
    main()
