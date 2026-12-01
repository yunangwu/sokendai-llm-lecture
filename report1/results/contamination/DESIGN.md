# Experiment design: benchmark contamination & format alignment in UltraData-Math L3

**Status:** run on 2026-12-01; results and deviations from this plan are in [README.md](README.md). Changes from the plan: the number signature uses all numbers (small ones too) because most GSM8K items have at most 2 numbers above 10; the chance control borrows another item's numbers instead of random digits; the BM25 route became a second-stage local-window re-score; no embeddings.

## Why ask

The card reports L3 gains on **MATH500 (+3.62)** and **GSM8K (+3.34)** over
Nemotron-CC 4plus. It says **nothing about decontamination**: the card contains no
"contamination", "decontam" or "n-gram" wording. Two facts make the question sharper:

1. **The L3 generators are strong chat LLMs:** Qwen2.5-72B-Instruct, Qwen3-32B and GLM-4.5.
   These models have very likely seen GSM8K and MATH. An LLM asked to "create a math
   problem" can reproduce a memorised benchmark item. That is a *generation-time*
   leak, and it can happen even when the seed web text is clean.
2. **The QA prompt has a Grade-School level.** It asks for "a concise math word problem
   … basic arithmetic … relatable, real-world scenarios … step-by-step solution"
   (`qa_synthesis.py` in the
   [L3-Generator space](https://huggingface.co/spaces/openbmb/UltraData-Math-L3-Generator)).
   That is very close to GSM8K's format. The Middle School, High School and College
   levels produce LaTeX solutions, which is closer to MATH.

## Questions

| | Question | Exp |
|---|---|---|
| Q1 | Do GSM8K-test / MATH500 items appear **verbatim** in L3? | A |
| Q2 | Do they appear as **paraphrases**, i.e. same problem in new words with the same numbers and answer? | B |
| Q3 | Is any leak **specific to the test split**, or does L3 just cover the benchmark distribution (train ≈ test)? | A, B (controls) |
| Q4 | Does synthesis **add** contamination compared with its web input (L3 vs L2/L1)? | A, B (controls) |
| Q5 | How much of L3 is **written in benchmark style**, even with no overlapping items? | C |

Out of scope: how much of the *score uplift* comes from style. Measuring that needs
training runs, so we can only measure how close the style is.

## Data

**Benchmarks (targets)**
- GSM8K test: 1,319 items (`openai/gsm8k`, `main`).
- MATH500: 500 items (`HuggingFaceH4/MATH-500`).

**Benchmark controls**
- GSM8K train (7,473) and MATH train (7,500, `EleutherAI/hendrycks_math`).
  These are same-distribution items that are not evaluated. If test hit rate ≈ train
  hit rate, the hits reflect coverage of public problems, not test-targeted leakage.
  If test hits are far below train hits, someone decontaminated.
- **Number-perturbed GSM8K test:** each number is replaced by a random value of
  similar magnitude. This estimates how often the number-signature rule in Exp B
  fires by chance.

**Corpus**

| Set | What | Size |
|---|---|---|
| L3 sample | 2 random shards per config (`random.Random(0)`), 4 configs = 8 of 200 shards | ~5 GB, ~3.3 M docs (~4 % of L3) |
| L2 shard | already downloaded (100k) | pre-synthesis input |
| L1 shard | already downloaded (51k) | raw web base rate |
| *(optional)* MegaMath-Web-Pro-Max | random sample | gated: you must accept its terms yourself |
| *(optional, Exp A only)* full L3 | stream all 200 shards: download → scan → delete | ~122 GB transfer, a few hours on CPU |

**Sampling caveat:** a 4 % sample estimates the *rate* of contaminated docs
(per million, with a Wilson CI). It cannot say whether a *specific* benchmark item is
absent from L3: an item present once in the full set lands in our sample only ~4 %
of the time. Per-item answers need the optional full scan.

## Exp A: verbatim overlap (13-gram)

- **Tokenise:** lowercase, `\w+` tokens, keep numbers. LaTeX commands become
  words (`frac`, `sqrt`), so one tokeniser works for both benchmarks.
- **Index:** all 13-grams of each benchmark question/problem, with solutions
  indexed separately. Drop n-grams that occur in more than one benchmark item
  (boilerplate). Items with fewer than 20 tokens (common in MATH500) use 8-grams
  instead.
- **Scan:** stream every corpus doc, hash its n-grams (the same numpy rolling hash
  as `trace_lineage.py`), and test membership against the sorted benchmark array
  with `np.isin`. The benchmark side is tiny (~10⁵ hashes), so this is I/O-bound.
- **Hit levels per (doc, item):** `touch` = ≥ 1 shared n-gram;
  `strong` = ≥ 50 % of the item's n-grams found (Llama-2-style contamination ratio).
- **Report:**
  - contaminated docs per million for each L3 config, L2 and L1, with CI
  - the number of benchmark items with a strong hit
  - test vs train item hit rates
  - every strong hit checked by hand

## Exp B: paraphrase contamination (rule-based)

A paraphrase changes the wording but keeps the **numbers, named entities and final
answer**. That is the same idea as the lineage number check, which already found
carried-over OpenStax and AMC problems.

1. **Candidate retrieval** (two routes, results unioned):
   - **Signature scan:** a doc is a candidate if it contains
     ≥ max(3, n − 1) of the item's distinctive numbers inside one window of
     ≤ 2 × item length + 500 chars (reusing `min_window` from
     `verify_lineage_pairs.py`) **and** it contains the gold answer.
     - GSM8K gold answer = the number after `####`.
     - MATH500 gold answer = normalised `\boxed{}` content. Its LaTeX literals count
       as signature tokens too.
   - **Lexical scan:** BM25-style scoring with the index built on the *benchmark*
     side, using rare content words weighted by IDF from the corpus sample. Stream
     the corpus and keep the top 20 docs per item in a heap. Memory is O(benchmark),
     so 3 M docs is fine on a laptop.
2. **Features per candidate pair:**
   - number Jaccard
   - answer match
   - content-word Jaccard
   - shared proper nouns (GSM8K names such as "Janet" and "Natalia" are very
     distinctive)
   - 13-gram coverage from Exp A
3. **Classes:**
   - `verbatim`: Exp A strong hit
   - `paraphrase`: same numbers + same answer + entity or word overlap
   - `template-sibling`: same structure, different numbers or answer. This is
     *style*, not contamination, and it feeds Exp C.
   - `unrelated`
4. **Calibration:**
   - Run the same rules on the number-perturbed items to get the chance rate.
   - Run them on train items to get the test-vs-train comparison.
   - Run them on the L2/L1 shards to get the pre-synthesis rate.
   - Label up to 200 top candidates by hand. The final rates use only
     hand-confirmed classes.
5. *(optional, not rule-based)* Re-rank the candidates with a small CPU embedding
   model (MiniLM/bge-small, ~33 M params). Only ~40k candidate pairs would be
   embedded, not the corpus. Skip it if you want a strictly rule-based pipeline.

**Generation-time leak check (Q4):** for each confirmed L3 hit, look for its seed
using the lineage index. Two cases:
- **source contains the item:** the leak was inherited from the web.
- **source found, item absent:** the generator added it.

This only works for docs whose source is in our L2 shard, so expect only anecdotes.

## Exp C: format alignment

**Unit:** one document. Released L3-QA content is `problem + "\n" + solution`,
because the generator's `<problem>/<solution>` tags are stripped. Split at the first
blank line or newline. Verify this split on the samples first.

**Rule features**, computed on GSM8K, MATH500, each L3 config, L2 and L1:

| Group | Features |
|---|---|
| Shape | single problem+solution?; problem words; solution words; step count (`Step n`, numbered lines) |
| GSM8K-ness | no LaTeX; problem ends in `?`; `How many/How much`; named person; money/unit words; all numbers integers ≤ 10⁴; integer final answer |
| GSM8K answer markers | `####`; `<<a*b=c>>` calculator annotations; "The answer is" |
| MATH-ness | LaTeX density (delimiters per 100 words); `\boxed{}`; subject keyword hits for the 7 MATH subjects |
| Inferred QA level | a rule that maps each L3-QA doc to grade-school / middle / high / college (e.g. grade-school = no LaTeX + arithmetic-only + short) |

**Report:**
- A feature-rate heatmap (corpora × features).
- **GSM8K-shaped share:** docs that satisfy the GSM8K-ness conjunction. Its
  precision is checked against held-out GSM8K items (they should score near 100 %)
  and against L1 (near 0 %).
- **MATH-shaped share**, defined the same way.
- Length distributions overlaid on GSM8K and MATH500.
- The `template-sibling` counts from Exp B, as direct evidence of "same style,
  different problem".

*(optional)* A tiny logistic regression on the hand features only (GSM8K vs L2,
sklearn, seconds on CPU) as a single style score.

## Outputs

```
results/contamination/
  DESIGN.md                this file
  summary.json             all rates + CIs + params
  exp_a_hits.csv           doc ↔ item n-gram hits
  exp_b_candidates.csv     candidate pairs + features + rule class
  manual_labels.csv        hand verdicts
  exp_c_features.csv.gz    per-doc features (sampled)
figures/
  contamination_rates.png  docs/M by corpus × benchmark (test vs train)
  format_heatmap.png       feature rates by corpus
```

Scripts: `scripts/fetch_benchmarks.py`, `scripts/contamination_ngram.py` (A),
`scripts/contamination_paraphrase.py` (B), `scripts/format_alignment.py` (C).

## Expected results / how to read them

- **Few or no verbatim hits, with test ≈ train:** no evidence of targeted leakage.
  The card's numbers are not obviously inflated by copying.
- **Test hits > 0 and L3 rate > L2 rate:** synthesis (the generator LLM) is adding
  benchmark items. This is the most interesting possible finding.
- **High GSM8K-shaped share in L3-QA but ≈ 0 in L2/L1:** part of the GSM8K gain
  plausibly comes from format matching. That is a fair point for the report, even
  with zero contamination.

## Cost

- **Download:** ~5 GB (8 shards) + benchmarks (< 10 MB).
- **CPU time:** Exp A ≈ minutes; Exp B ≈ tens of minutes; Exp C ≈ minutes.
- **Hand checking:** ~200 pairs.
- **No GPU, no API.**
