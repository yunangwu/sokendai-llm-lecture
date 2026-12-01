"""Shared helpers for the contamination experiments (see results/contamination/DESIGN.md)."""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BENCH = ROOT / "data" / "benchmarks"
OUT = ROOT / "results" / "contamination"

TARGETS = ["gsm8k_test", "math500"]
CONTROLS = ["gsm8k_train", "math_train"]
PERTURBED = {"gsm8k_test_perturbed": "gsm8k_test", "math500_perturbed": "math500"}

WORD = re.compile(r"\w+")
NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
MASK_BITS = 20                       # hashed vocabulary size for sparse matrices
STOP = set("""the and for that with this from are was were what how many much does did have has
had will would can could should into each than then there their they them his her she him its
you your our who whom which when where why all any some more most other such only own same too
very just but not nor out off over under again further once here both few per also been being
let find total number one two three four five six seven eight nine ten use using given value
answer solution problem step first second third next last get got make made take each""".split())


def deterministic_hash() -> None:
    """Re-exec with PYTHONHASHSEED=0 so str hashes agree across runs and worker processes."""
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])


# ------------------------------------------------------------------- corpora
def corpora() -> dict[str, dict]:
    """name -> {path, tier, config}. 8 sampled L3 shards + the lineage shards."""
    out = {}
    for name, p in json.loads((ROOT / "data/ultradata-math/contamination_shards.json").read_text()).items():
        out[name] = {"path": str(RAW / p), "tier": "L3", "config": name.rsplit("-", 1)[0]}
    lin = json.loads((ROOT / "data/ultradata-math/lineage_shards.json").read_text())
    out["L3-QA-Synthetic-0002"] = {"path": str(RAW / lin["L3-QA"]), "tier": "L3", "config": "L3-QA-Synthetic"}
    out["L2-00108"] = {"path": str(RAW / lin["L2"]), "tier": "L2", "config": "L2"}
    out["L1-2019-35-0010"] = {"path": str(RAW / lin["L1"]), "tier": "L1", "config": "L1"}
    return out


# ---------------------------------------------------------------- benchmarks
def load_bench(name: str) -> list[dict]:
    return [json.loads(l) for l in (BENCH / f"{name}.jsonl").open()]


def perturb(items: list[dict], seed: int = 0) -> list[dict]:
    """Chance control for the number signature: keep each item's wording but give it the
    numbers (in order, cycled) and the answer of another random item of the same set, so
    the numbers stay as 'natural' as real benchmark numbers but no longer belong together."""
    rng = random.Random(seed)
    nums = [[m.group() for m in NUM.finditer(THOUSANDS.sub("", it["question"]))] for it in items]
    out = []
    for i, it in enumerate(items):
        j = rng.randrange(len(items) - 1)
        j += j >= i
        donor = nums[j] or ["1"]
        cnt = iter(range(10 ** 6))
        q = NUM.sub(lambda m: donor[next(cnt) % len(donor)], THOUSANDS.sub("", it["question"]))
        out.append({**it, "id": it["id"] + "_pert", "question": q, "answer": items[j]["answer"]})
    return out


def all_items() -> dict[str, list[dict]]:
    sets = {n: load_bench(n) for n in TARGETS + CONTROLS}
    for p, src in PERTURBED.items():
        sets[p] = perturb(sets[src])
    return sets


# ----------------------------------------------------------------- numbers
def canon(m: str) -> str:
    return m.rstrip("0").rstrip(".") if "." in m else (m.lstrip("0") or "0")


def num_positions(t: str, small: bool = False) -> list[tuple[int, str]]:
    """(pos, canonical) for every number; bare 0-10 only when `small`."""
    out = []
    for m in NUM.finditer(THOUSANDS.sub("", t)):
        c = canon(m.group())
        if small or not (c.isdigit() and int(c) <= 10):
            out.append((m.start(), c))
    return out


def all_numbers(t: str) -> set[str]:
    return {canon(m.group()) for m in NUM.finditer(THOUSANDS.sub("", t))}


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


def norm_answer(a: str) -> str:
    a = re.sub(r"\\(left|right|!|,|;|\s)", "", a).replace("dfrac", "frac").replace("tfrac", "frac")
    return re.sub(r"\s+|\$", "", a)


def answer_in_doc(answer: str, doc_nums: set[str], doc_text: str) -> bool:
    a = answer.strip().replace(",", "")
    if NUM.fullmatch(a.lstrip("-")):
        return canon(a.lstrip("-")) in doc_nums
    na = norm_answer(answer)
    return len(na) >= 3 and na in norm_answer(doc_text)


# ------------------------------------------------------------------- words
def tokens(t: str) -> list[str]:
    return WORD.findall(THOUSANDS.sub("", t).lower())


def content_words(toks: list[str]) -> set[str]:
    return {w for w in toks if len(w) >= 3 and w.isalpha() and w not in STOP}


def bucket(w: str) -> int:
    return hash(w) & ((1 << MASK_BITS) - 1)


_POW = {}


def ngram_hashes(toks: list[str], k: int) -> np.ndarray:
    """Unique rolling hashes of word k-grams (k mixed into the seed so 8- and 13-grams differ)."""
    if len(toks) < k:
        return np.empty(0, dtype=np.uint64)
    if k not in _POW:
        _POW[k] = np.uint64(1_000_003) ** np.arange(k - 1, -1, -1, dtype=np.uint64)
    a = np.fromiter((hash(w) for w in toks), dtype=np.int64, count=len(toks)).view(np.uint64)
    win = np.lib.stride_tricks.sliding_window_view(a, k)
    with np.errstate(over="ignore"):
        h = (win * _POW[k]).sum(axis=1) + np.uint64(k)
        h = (h ^ (h >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9)
    return np.unique(h)
