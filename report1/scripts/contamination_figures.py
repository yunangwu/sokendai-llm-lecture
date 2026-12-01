"""Figures for the contamination / format experiments (static PNGs for the report).

  figures/format_alignment.png   GSM8K-shaped and MATH-shaped share per corpus (Exp C)
  figures/verbatim_test_vs_train.png  share of MATH500 vs MATH-train problems found verbatim,
                                  per tier (Exp A, problems with >= 20 tokens)
"""

from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from contam_common import OUT, ROOT  # noqa: E402

FIG = ROOT / "figures"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a8a7a1"   # categorical slots 1-2 + reference gray
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})

ORDER = ["GSM8K test", "MATH500", "L1", "L2", "L3-QA-Synthetic", "L3-Conversation-Synthetic",
         "L3-Multi-Style-Synthetic", "L3-Textbook-Exercise-Synthetic"]
LABEL = {"L1": "L1 web", "L2": "L2 selected web", "L3-QA-Synthetic": "L3 QA",
         "L3-Conversation-Synthetic": "L3 Conversation", "L3-Multi-Style-Synthetic": "L3 Multi-Style",
         "L3-Textbook-Exercise-Synthetic": "L3 Textbook-Exercise"}


def hbar(ax, names, vals, title, colors):
    y = range(len(names))[::-1]
    ax.barh(list(y), vals, color=colors, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + 1.2, yi, f"{v:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y), names)
    ax.set_xlim(0, 112)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def format_alignment() -> None:
    rows = {r["corpus"]: r for r in csv.DictReader((OUT / "exp_c_format.csv").open())}
    names = [LABEL.get(n, n) for n in ORDER]
    colors = [GRAY if n in ("GSM8K test", "MATH500") else BLUE for n in ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    hbar(axes[0], names, [float(rows[n]["gsm8k_shaped"]) for n in ORDER], "GSM8K-shaped docs (%)", colors)
    hbar(axes[1], names, [float(rows[n]["math_shaped"]) for n in ORDER], "MATH-shaped docs (%)", colors)
    fig.suptitle("Format alignment: rule-based style match (gray = the benchmark itself)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "format_alignment.png")
    print("wrote figures/format_alignment.png")


def test_vs_train() -> None:
    s = json.loads((OUT / "summary.json").read_text())["exp_a_test_vs_train_long_items"]
    tiers = [("L1", "L1 web"), ("L2", "L2 selected web"), ("L3", "L3 synthetic")]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    h = 0.36
    for k, (tier, lab) in enumerate(tiers):
        r = s[tier]["math500_vs_math_train"]
        y = len(tiers) - 1 - k
        for off, rate, hit, n, c in [(+h / 2, r["train_rate_pct"], r["train_items_hit"], r["train_long_items"], ORANGE),
                                     (-h / 2, r["test_rate_pct"], r["test_items_hit"], r["test_long_items"], BLUE)]:
            ax.barh(y + off, rate, height=h - 0.04, color=c)
            ax.text(rate + 0.04, y + off, f"{rate:.2f}%  ({hit}/{n:,})", va="center", fontsize=8.5, color=INK)
        ax.text(4.95, y, f"Fisher p = {r['fisher_p']:.2g}", va="center", ha="right", fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(tiers))[::-1], [f"{lab}\n({s[t]['docs']:,} docs)" for t, lab in tiers])
    ax.set_xlim(0, 5)
    ax.set_xlabel("problems found verbatim (≥50% of 13-grams in one doc), % of problems")
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              labels=["MATH train (control)", "MATH500 (test)"], loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, frameon=False, fontsize=8.5)
    ax.set_title("MATH test vs train problems found verbatim, by tier", loc="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "verbatim_test_vs_train.png")
    print("wrote figures/verbatim_test_vs_train.png")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    format_alignment()
    test_vs_train()
