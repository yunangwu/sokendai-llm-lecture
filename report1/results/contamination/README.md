# Benchmark contamination & format alignment in UltraData-Math L3

**Question:** Are GSM8K-test or MATH500 problems in L3, either verbatim or paraphrased?
Is L3 written in benchmark style even where it doesn't copy?

The card reports MATH500 +3.62 and GSM8K +3.34 and says nothing about
decontamination. The L3 generators were Qwen2.5-72B, Qwen3-32B and GLM-4.5.

Plan and rationale: [DESIGN.md](DESIGN.md). Step-by-step replication of the verbatim result: [REPLICATE.md](REPLICATE.md). Everything below is rule-based and was run on
a CPU (no GPU, no API).

## Setup

| | |
|---|---|
| **Targets** | GSM8K test (1,319), MATH500 (500) |
| **Controls** | GSM8K train (7,473), MATH train (7,500): same distribution, not evaluated. Also *perturbed* targets: each item gets another item's numbers and answer (chance level for the number rule) |
| **L3 sample** | 9 shards = 2 random shards × 4 configs (`random.Random(0)`) + the L3-QA shard from the lineage study. **3.80 M docs ≈ 4.7 % of L3** |
| **Baselines** | the L2 shard (100k docs) and the L1 shard (51k docs) from the lineage study |

Run order: `fetch_benchmarks.py` → `contamination_scan.py` (~9 min for the L3 shards on 10
cores; the L1/L2 shards take longer because their docs are long) →
`contamination_summarize.py` → `contamination_paraphrase.py` → `format_alignment.py` →
`contamination_figures.py`.

## Results

### A. Verbatim overlap (word 13-grams; 8-grams for questions < 20 tokens)

A hit means **≥ 50 % of an item's n-grams appear in one doc**. Every test-set hit was
reviewed with an LLM agent (Claude Opus 5.5), which read the matched document and
assigned a verdict ([manual_labels.csv](manual_labels.csv)).

| | L3 sample (3.80 M docs) | L2 shard (100k) | L1 shard (51k) |
|---|---|---|---|
| GSM8K test items hit | **0** | 1 (test-prep quiz) | 0 |
| MATH500 items, raw hits | 7 | 5 | 0 |
| MATH500 items, **confirmed on review** | **3** (#345 verbatim in a dialogue, #270 via its 2007 AMC 12A source, #121 a common textbook equation) | **4–5** (AoPS / AMC / forum pages) | 0 |

Most raw L3 hits on MATH500 are false. They are 8-gram matches on generic wording,
e.g. "the number of ways to arrange the letters of the word …" (the word ELLIPSE
never appears).

**Test vs train** (problems with ≥ 20 tokens only, where 13-gram matching is reliable):

![](../../figures/verbatim_test_vs_train.png)

| Tier | MATH500 hit | MATH train hit | Fisher p |
|---|---|---|---|
| L2 selected web | 1.36 % (5/369) | 2.17 % (117/5,390) | 0.35, no difference |
| **L3 synthetic** | **0.27 % (1/369)** | **3.02 % (163/5,390)** | **0.0005**, test ≈ 11× rarer |

The web data L3 is built from (L2) contains MATH test problems at about the train rate.
L3 does not: train problems are copied or quoted about as often as in L2, but test
problems almost never appear. Two explanations fit this:
- **Filtering.** Something in the L3 pipeline removed MATH-test material. That could be
  the L3 seed datasets (the card lists Nemotron-CC-Math, MegaMath and FineMath) or a
  filter at generation time.
- **Chance.** Only 369 test items is a small sample, but p = 0.0005.

For GSM8K, verbatim reuse is too rare to compare: 0/1,306 test vs 4/7,382 train in L3.
The 4 train hits are the same word problem with a name swapped (James → Charlie),
which points to older textbook problems that GSM8K itself resembles.

### B. Paraphrase contamination (number signature + local word overlap)

**Candidate rule:** a doc that holds *all* the question's numbers (small ones included)
close together, plus the gold answer, plus some of the item's rare words.

**Second stage:** re-score each candidate on the local span around the matched numbers,
as the share of the item's content words found there. This step was needed because
long compilation docs (5,000-word dialogues) score 1.0 at doc level for any item.

Distinct items with a candidate at or above each local-overlap threshold, **real vs chance
(perturbed)**, in the L3 sample:

| local overlap ≥ | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| GSM8K test | 82 vs 76 | 29 vs 29 | 13 vs 11 | 3 vs 3 | 0 vs 0 |
| MATH500 | 16 vs 11 | 9 vs 4 | 5 vs 2 | 2 vs 0 | 2 vs 0 |

**GSM8K:** real items do no better than chance at any threshold. The best match for each
item at ≥ 0.7 was reviewed with an LLM agent (Claude Opus 5.5). All were problems on the same theme whose numbers
happened to coincide (e.g. a temperature-change problem with different values). **There
is no evidence of GSM8K paraphrases.**

**MATH500:** the small excess over chance is explained by the problems already found in
A, plus one hand-found paraphrase: #343 (license plates with 2 distinct letters and
2 distinct digits, wrapped in a story, same answer of 58,500). #86 (shirts/pants/hats)
appears only as a harder sibling with a colour constraint. That sibling is itself a
MATH counting problem.

Review file: [exp_b_review.md](exp_b_review.md). All candidates with local overlap ≥ 0.5:
[exp_b_local.csv](exp_b_local.csv).

### C. Format alignment

Rule-based style features on 20k random docs per config, compared with the benchmarks
themselves:

![](../../figures/format_alignment.png)

- **GSM8K-shaped** means all of the following:
  - no LaTeX
  - 40–400 words
  - asks "how many / how much / …"
  - plain integer or money numbers only

  84 % of GSM8K test items pass this rule.
- **18.4 % of L3-QA docs are GSM8K-shaped**, against 0.6 % of L2 (the generator's
  input) and 1.8 % of L1: a **~30× enrichment**. Hand-checked examples are textbook
  GSM8K: a named person, everyday quantities, a numbered step-by-step solution. This
  matches the generator's *Grade School* QA prompt ("concise math word problem…
  relatable, real-world scenarios… step-by-step solution").
- **The other L3 configs are not GSM8K-shaped** (≤ 0.3 %). Conversation, Multi-Style and
  Textbook-Exercise are LaTeX-heavy and closer to MATH. MATH-shaped means LaTeX plus
  `\boxed{}`, or ≥ 3 LaTeX tokens per 100 words. That rule is looser than the GSM8K one.
- **L3 does not copy GSM8K's surface markup:** `#### answer` lines and `<<a*b=c>>`
  calculator annotations are ~0 %. Only `\boxed{}` shows up, in 7 % of L3-QA docs.

Full feature table: [exp_c_format.csv](exp_c_format.csv).

## Bottom line

1. **No GSM8K-test contamination was found** in a 4.7 % sample of L3: no verbatim copies,
   and paraphrase candidates at chance level.
2. **MATH500 contamination is rare** (3 verbatim + 1 paraphrase among 369–500 items in
   3.8 M docs). Test problems are about **11× rarer than MATH-train problems** in L3, while
   the L2 web data has them at about the train rate. Some upstream step appears to
   remove MATH-test material.
3. **Format alignment is real.** About one in five L3-QA docs is a GSM8K-style
   grade-school word problem with a step-by-step solution. That shape is almost absent
   from the web data it was generated from. Part of the GSM8K gain can plausibly come
   from this style match rather than from new reasoning skill. Measuring how much would
   need training runs; this analysis can't.

## Limits

- **Sample, not census.** A specific test item that sits in the other 95 % of L3 would
  be missed. The rates hold for the sample; absence of any single item is not proven.
  The optional full scan of all 200 L3 shards was not run.
- **Rule-based paraphrase detection** misses rewrites that change the numbers or most of
  the wording. Embedding-based re-ranking was skipped, as planned, to stay GPU/API-free.
- **The L2 and L1 baselines are one shard each** (100k and 51k docs). Their item counts
  are small.
- **The GSM8K-shaped and MATH-shaped rules are heuristics.** GSM8K-shaped catches 84 % of
  GSM8K test and ≤ 2 % of web docs. MATH-shaped is broad.

## Files

| File | Content |
|---|---|
| `summary.json` | all rates, CIs, test-vs-train tests, local-overlap tables, format table |
| `exp_a_strong.csv` | every doc ↔ item pair with ≥ 50 % n-gram coverage |
| `exp_b_local.csv` | paraphrase candidates with local overlap ≥ 0.5 (real + perturbed) |
| `exp_b_review.md` | best local match per target item (≥ 0.7), side by side |
| `exp_c_format.csv` | format feature rates per corpus |
| `manual_labels.csv` | review verdicts (assigned with an LLM agent, Claude Opus 5.5) |
| `REPLICATE.md` | commands to reproduce the verbatim-match numbers |
| `scan/` | raw per-shard scan output (gitignored, ~340 MB; rerun `contamination_scan.py`) |
