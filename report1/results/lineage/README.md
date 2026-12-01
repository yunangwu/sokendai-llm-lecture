# Can L3 be traced back to L2 / L1?

**Question.** UltraData-Math has three tiers (L1 web → L2 selected → L3
synthetic). The released files carry no lineage fields: L3 = `uid`+`content`,
L2 = `content`+`quality_label`; only L1 keeps Common Crawl provenance in `meta`.
Can we recover lineage from content alone, rule-based, on a CPU?

**Setup.** One shard per tier, picked with `random.Random(0)`
([`lineage_shards.json`](../../data/ultradata-math/lineage_shards.json)):

| Tier | Shard | Docs | Share of tier |
|---|---|---:|---:|
| L1 | `CC-MAIN-2019-35/…part-0010-of-15` | 51,340 | 0.060 % |
| L2 | `…L2-part-00108-of-00138` | 100,000 | 0.730 % |
| L3-QA | `…QA-Synthetic-part-0002-of-50` (first 100k docs) | 100,000 | 0.369 % |

Scripts: [`trace_lineage.py`](../../scripts/trace_lineage.py) →
[`verify_lineage_pairs.py`](../../scripts/verify_lineage_pairs.py) →
[`show_lineage_pairs.py`](../../scripts/show_lineage_pairs.py).
Raw shards (~1.4 GB) live in `data/raw/` (gitignored).

## Results

### Test 0: L3 `uid` = L1 Common Crawl `record_id`?
Not testable on this shard: every L1 row from CC-MAIN-2019-35 has an empty
`record_id`. The public L3 generator code never assigns a `uid` either, so it
was most likely created at release time and links to nothing.

### Test 1: L2 is a verbatim, shuffled subset of L1. ✅
Exact matches after whitespace normalization: **58**, against **59.7** expected
if L2 were a uniform random subset of L1 spread evenly over shards.
With alnum-only normalization: 71. Lineage **L2 → L1 is recoverable by exact
hashing**, which also restores URL/timestamp for L2 docs.

### Test 2: L3-QA → source is mostly *not* recoverable lexically. ⚠️
1. **Candidate search.** Word 5-gram shingles (1/8 hash-sampled, df ≤ 20).
   The best reference doc for each L3 doc gives 10,279 candidates with ≥ 3
   shared shingles. Best containment is low for almost every doc (median bin 0–0.05).
2. **Number check.** A carried-over problem keeps its specific numbers close
   together in the source. 810 candidates pass, but the null baseline (random
   source of similar length) passes **373**, so this check alone is noisy.
3. **Manual check** of the 21 pairs with ≥ 8 shared shingles that pass the
   number check ([`manual_check_strong.csv`](manual_check_strong.csv)):
   **8 confirmed, 2 likely, 2 unclear, 9 false**. Every confirmed source is an L2 doc.

If every L3-QA doc came from one L2 doc, about **730** of our 100k L3 docs
should have their source in this L2 shard. We confirm **~10**, about **1–2 %**
of that upper bound.

**Interpretation.** Almost all L3-QA docs are *new* problems on the source's
topic, not paraphrases. Rule-based matching recovers lineage only when the
generator carried a problem or table over verbatim: textbook exercises
(OpenStax), competition problems (AMC), data tables. We cannot tell
"derived but rewritten beyond recognition" apart from "seeded from elsewhere";
the card also lists Nemotron-CC-Math, MegaMath and FineMath as L3 seed data.

See [`examples_derived.md`](examples_derived.md) for side-by-side pairs.

## Files
| File | Content |
|---|---|
| `summary.json` | all test numbers + parameters |
| `l3_candidate_pairs.csv` | best reference doc per L3 doc (≥ 3 shared shingles) |
| `l3_pairs_verified.csv` | + number-overlap features and rule class |
| `l3_best_containment.npy` | best containment score for each of the 100k L3 docs |
| `manual_check_strong.csv` | hand verdicts for the 21 strongest pairs |
| `examples_derived.md` | confirmed source ↔ L3 pairs, side by side |
