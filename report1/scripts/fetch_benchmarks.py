"""Fetch the contamination targets/controls and pick the L3 shards to scan.

Benchmarks -> data/benchmarks/<name>.jsonl with a common schema:
  id, bench, split, question, solution, answer, [subject, level]

  gsm8k_test   openai/gsm8k main/test         (target)
  gsm8k_train  openai/gsm8k main/train        (control)
  math500      HuggingFaceH4/MATH-500 test    (target)
  math_train   EleutherAI/hendrycks_math */train (control)

Also writes data/ultradata-math/contamination_shards.json: 2 random shards per
L3 config (random.Random(0)), and prints the `hf download` command for them.
"""

from __future__ import annotations

import io
import json
import random
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "benchmarks"
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]
L3_CONFIGS = ["QA-Synthetic", "Conversation-Synthetic", "Multi-Style-Synthetic",
              "Textbook-Exercise-Synthetic"]
SHARDS_PER_CONFIG = 2


def get(repo: str, path: str) -> bytes:
    with urllib.request.urlopen(HF.format(repo=repo, path=path), timeout=120) as r:
        return r.read()


def last_boxed(s: str) -> str:
    """Content of the last \\boxed{...} (or \\fbox{...}) with brace matching."""
    i = max(s.rfind("\\boxed"), s.rfind("\\fbox"))
    if i < 0:
        return ""
    j = s.find("{", i)
    if j < 0:
        return ""
    depth = 0
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k].strip()
    return ""


def gsm8k(split: str) -> list[dict]:
    t = pq.read_table(io.BytesIO(get("openai/gsm8k", f"main/{split}-00000-of-00001.parquet")))
    out = []
    for i, r in enumerate(t.to_pylist()):
        sol, ans = r["answer"].rsplit("####", 1)
        out.append({"id": f"gsm8k_{split}_{i}", "bench": "gsm8k", "split": split,
                    "question": r["question"], "solution": r["answer"],
                    "answer": ans.strip().replace(",", "")})
    return out


def math500() -> list[dict]:
    rows = [json.loads(l) for l in get("HuggingFaceH4/MATH-500", "test.jsonl").decode().splitlines()]
    return [{"id": f"math500_{i}", "bench": "math", "split": "test", "question": r["problem"],
             "solution": r["solution"], "answer": r["answer"], "subject": r["subject"],
             "level": r["level"], "unique_id": r["unique_id"]} for i, r in enumerate(rows)]


def math_train() -> list[dict]:
    out = []
    for s in MATH_SUBJECTS:
        t = pq.read_table(io.BytesIO(get("EleutherAI/hendrycks_math", f"{s}/train-00000-of-00001.parquet")))
        for r in t.to_pylist():
            out.append({"id": f"math_train_{len(out)}", "bench": "math", "split": "train",
                        "question": r["problem"], "solution": r["solution"],
                        "answer": last_boxed(r["solution"]), "subject": r["type"], "level": r["level"]})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sets = {"gsm8k_test": gsm8k("test"), "gsm8k_train": gsm8k("train"),
            "math500": math500(), "math_train": math_train()}
    for name, rows in sets.items():
        with (OUT / f"{name}.jsonl").open("w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name:12s} {len(rows):6,d}  empty answers: {sum(not r['answer'] for r in rows)}")

    rng = random.Random(0)
    shards = {}
    for c in L3_CONFIGS:
        for p in sorted(rng.sample(range(50), SHARDS_PER_CONFIG)):
            shards[f"L3-{c}-{p:04d}"] = (f"data/UltraData-Math-L3/{c}/"
                                         f"UltraData-Math-L3-{c}-part-{p:04d}-of-50.parquet")
    path = ROOT / "data" / "ultradata-math" / "contamination_shards.json"
    path.write_text(json.dumps(shards, indent=2) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    print("hf download openbmb/UltraData-Math --repo-type dataset --local-dir report1/data/raw",
          *shards.values())


if __name__ == "__main__":
    main()
