"""Exp C: is the data written in benchmark style? Rule-based format features.

Each corpus is sampled (N_SAMPLE random docs, random.Random(0)) and compared with the
benchmarks themselves (doc = question + newline + solution). Feature rates in % of docs.

GSM8K-shaped (conjunction): no LaTeX, 40-400 words, asks "how many / how much / ...",
  and every number is a plain integer or money-style decimal (<= 2 places).
MATH-shaped: LaTeX present, <= 800 words, and a \\boxed{} answer or a single problem/solution
  with LaTeX density >= 3 per 100 words.

Writes results/contamination/exp_c_format.csv and adds exp_c to summary.json.
"""

from __future__ import annotations

import csv
import json
import random
import re

import pyarrow.parquet as pq

from contam_common import OUT, corpora, load_bench

N_SAMPLE = 20_000
# inline $...$ only counts when it holds a math character, so "$2 ... $18" (money) does not
LATEX = re.compile(r"\\\(|\\\[|\$[^$\n]*[\\^_{}][^$\n]*\$|\\frac|\\sqrt|\\cdot|\\times|\\boxed|\\text|\^\{|_\{")
ASK = re.compile(r"\b(how many|how much|how long|how far|how old|what is the total|what was the total)\b", re.I)
NUMS = re.compile(r"\d[\d,]*(?:\.\d+)?")
FEATS = {
    "latex": lambda t, w: bool(LATEX.search(t)),
    "latex_per_100w": None,  # numeric, handled separately
    "boxed": lambda t, w: "\\boxed" in t,
    "gsm_calc_<<>>": lambda t, w: bool(re.search(r"<<[^<>]*=[^<>]*>>", t)),
    "gsm_####": lambda t, w: bool(re.search(r"(?m)^####\s*-?[\d,.]+\s*$", t)),  # GSM8K answer line
    "answer_is": lambda t, w: bool(re.search(r"\bthe (final )?answer is\b", t, re.I)),
    "asks_how_many/much": lambda t, w: bool(ASK.search(t)),
    # "$12.50" not followed by a closing "$" on the same line (that would be inline LaTeX)
    "money": lambda t, w: bool(re.search(r"\bdollars?\b|\bcents?\b|(?<![$\\])\$\d[\d,]*(?:\.\d\d)?(?![^\n$]*\$)", t)),
    "step_markers": lambda t, w: bool(re.search(r"(?im)^\s*(step\s*\d+|\d+\.\s)", t)),
    "markdown_heading": lambda t, w: bool(re.search(r"(?m)^#{1,4}\s+(?![-\d,.]+\s*$)\S", t)),
    "dialogue_turns": lambda t, w: bool(re.search(r"(?im)^(teacher|student|user|assistant)\s*:", t)),
}


def int_like(t: str) -> bool:
    for m in NUMS.finditer(t):
        s = m.group().replace(",", "")
        if "." in s and len(s.split(".")[1]) > 2:
            return False
    return True


def features(t: str) -> dict:
    w = len(t.split())
    f = {k: fn(t, w) for k, fn in FEATS.items() if fn}
    f["latex_per_100w"] = len(LATEX.findall(t)) / max(w, 1) * 100
    f["words"] = w
    f["gsm8k_shaped"] = (not f["latex"] and 40 <= w <= 400 and f["asks_how_many/much"] and int_like(t))
    f["math_shaped"] = (f["latex"] and w <= 800 and (f["boxed"] or f["latex_per_100w"] >= 3))
    return f


def sample_corpus(path: str) -> list[str]:
    col = pq.read_table(path, columns=["content"]).column("content")
    idx = sorted(random.Random(0).sample(range(len(col)), min(N_SAMPLE, len(col))))
    return [col[i].as_py() or "" for i in idx]


def main() -> None:
    cs = corpora()
    pick = {}  # one shard per config is enough for style
    for n, info in cs.items():
        pick.setdefault(info["config"], info["path"])
    docs = {"GSM8K test": [i["question"] + "\n" + i["solution"] for i in load_bench("gsm8k_test")],
            "MATH500": [i["question"] + "\n" + i["solution"] for i in load_bench("math500")]}
    for cfg, path in pick.items():
        docs[cfg] = sample_corpus(path)

    rows = []
    for name, ds in docs.items():
        fs = [features(t) for t in ds]
        r = {"corpus": name, "n": len(fs)}
        for k in fs[0]:
            if k in ("words", "latex_per_100w"):
                v = sorted(f[k] for f in fs)
                r[f"median_{k}"] = round(v[len(v) // 2], 1)
            else:
                r[k] = round(100 * sum(f[k] for f in fs) / len(fs), 2)
        rows.append(r)
        print(f"{name:32s} gsm8k_shaped={r['gsm8k_shaped']:6.2f}%  math_shaped={r['math_shaped']:6.2f}%  "
              f"latex={r['latex']:6.2f}%  boxed={r['boxed']:6.2f}%  median_words={r['median_words']}")

    with (OUT / "exp_c_format.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    sp = OUT / "summary.json"
    s = json.loads(sp.read_text()) if sp.exists() else {}
    s["exp_c_format"] = {"n_sample": N_SAMPLE, "rows": rows}
    sp.write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
