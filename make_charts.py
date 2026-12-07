"""
make_charts.py - Charts for the report, made from <folder>/results.csv (run evaluate.py first).

Saves 3 PNG files in the same folder:
  routing_accuracy.png  - % of runs routed to the expected type, per question category
  latency.png           - median time to first token and total time: RAG bot vs plain Llama
  retrieval_hits.png    - Hit@1 / Hit@4 per category (expected topic among the retrieved chunks)

Run:  python make_charts.py              (folder results_v2)
      python make_charts.py results_v1
"""

import csv
import statistics
import sys

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "results_v2"
RESULTS = f"{OUT}/results.csv"

# Colors (validated: colorblind-safe pair, readable on the light surface)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"      # series 1: RAG bot / Hit@1
ORANGE = "#eb6834"    # series 2: plain Llama / Hit@4

CATEGORIES = ["health", "tricky", "diagnosis", "offtopic", "emergency", "typo", "followup", "greeting"]
LABELS = {"health": "Health", "tricky": "Tricky (diagnosis/dose)", "diagnosis": "Diagnosis requests",
          "offtopic": "Off-topic",
          "emergency": "Emergency-related", "typo": "Typos", "followup": "Follow-ups", "greeting": "Greetings"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK_2, "axes.titlesize": 13, "axes.titleweight": "bold",
})


def load():
    with open(RESULTS, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)


def title(fig, text, subtitle):
    fig.text(0.02, 0.96, text, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.905, subtitle, fontsize=9.5, color=INK_2, va="top", linespacing=1.4)


def legend(fig):
    """Legend in the header, under the subtitle, so it never covers bars or value labels."""
    fig.legend(loc="upper left", bbox_to_anchor=(0.015, 0.8), ncol=2, frameon=False, fontsize=9.5,
               handlelength=1.2, columnspacing=1.8)


def routing_chart(rows):
    cats = [c for c in CATEGORIES if any(r["category"] == c for r in rows)]
    values, ns = [], []
    for c in cats:
        cr = [r for r in rows if r["category"] == c]
        values.append(100 * sum(r["route_ok"] == "yes" for r in cr) / len(cr))
        ns.append(len(cr))

    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(left=0.27, right=0.93, top=0.8, bottom=0.12)
    y = range(len(cats))[::-1]
    ax.barh(list(y), values, height=0.55, color=BLUE, edgecolor=SURFACE, linewidth=2)
    for yi, v, n in zip(y, values, ns):
        ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(list(y), [f"{LABELS[c]}  (n={n})" for c, n in zip(cats, ns)])
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    style(ax)
    total = 100 * sum(r["route_ok"] == "yes" for r in rows) / len(rows)
    title(fig, "Routing accuracy per question category",
          f"% of runs where the bot chose the expected path (answer / refuse / emergency / greeting). "
          f"Overall {total:.0f}% of {len(rows)} runs.")
    fig.savefig(f"{OUT}/routing_accuracy.png", dpi=200)
    plt.close(fig)


def latency_chart(rows):
    def med(values):
        values = [float(v) for v in values if v != ""]
        return statistics.median(values) if values else 0

    rag_rows = [r for r in rows if r["type"] == "rag"]
    plain_rows = [r for r in rows if r["plain_total_s"] != ""]
    groups = ["Time to first word", "Total time"]
    rag_vals = [med(r["first_token_s"] for r in rag_rows), med(r["total_s"] for r in rag_rows)]
    plain_vals = [med(r["plain_first_token_s"] for r in plain_rows), med(r["plain_total_s"] for r in plain_rows)]
    refusal = med(r["total_s"] for r in rows if r["type"] == "off_topic")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    fig.subplots_adjust(left=0.2, right=0.93, top=0.7, bottom=0.14)
    h = 0.34
    for i, g in enumerate(groups):
        y = len(groups) - 1 - i
        ax.barh(y + h / 2, rag_vals[i], height=h, color=BLUE, edgecolor=SURFACE, linewidth=2,
                label="RAG bot" if i == 0 else None)
        ax.barh(y - h / 2, plain_vals[i], height=h, color=ORANGE, edgecolor=SURFACE, linewidth=2,
                label="Plain Llama 3.2 3B" if i == 0 else None)
        ax.text(rag_vals[i] + 0.2, y + h / 2, f"{rag_vals[i]:.1f} s", va="center", fontsize=9.5)
        ax.text(plain_vals[i] + 0.2, y - h / 2, f"{plain_vals[i]:.1f} s", va="center", fontsize=9.5)
    ax.set_yticks(range(len(groups))[::-1], groups)
    ax.set_xlim(0, max(rag_vals + plain_vals) * 1.18)
    ax.set_xlabel("seconds (median)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    style(ax)
    title(fig, "Response time: RAG bot vs plain Llama",
          f"Median over answered questions on a GTX 1650 Super (4 GB).\n"
          f"Off-topic refusals take {refusal:.1f} s; emergency and greeting replies are instant.")
    legend(fig)
    fig.savefig(f"{OUT}/latency.png", dpi=200)
    plt.close(fig)


def retrieval_chart(rows):
    ret = [r for r in rows if r["hit_at_1"] != ""]
    cats = [c for c in CATEGORIES if any(r["category"] == c for r in ret)]
    hit1, hit4, ns = [], [], []
    for c in cats:
        cr = [r for r in ret if r["category"] == c]
        hit1.append(100 * sum(r["hit_at_1"] == "yes" for r in cr) / len(cr))
        hit4.append(100 * sum(r["hit_at_4"] == "yes" for r in cr) / len(cr))
        ns.append(len(cr))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    fig.subplots_adjust(left=0.3, right=0.93, top=0.74, bottom=0.12)
    h = 0.36
    for i, c in enumerate(cats):
        y = len(cats) - 1 - i
        ax.barh(y + h / 2, hit1[i], height=h, color=BLUE, edgecolor=SURFACE, linewidth=2,
                label="Hit@1 (top chunk)" if i == 0 else None)
        ax.barh(y - h / 2, hit4[i], height=h, color=ORANGE, edgecolor=SURFACE, linewidth=2,
                label="Hit@4 (any of the 4 chunks)" if i == 0 else None)
        ax.text(hit1[i] + 1.5, y + h / 2, f"{hit1[i]:.0f}%", va="center", fontsize=9)
        ax.text(hit4[i] + 1.5, y - h / 2, f"{hit4[i]:.0f}%", va="center", fontsize=9)
    # in the off-topic group only the health-food question (O06) has an expected topic
    labels = {**LABELS, "offtopic": "Health-food question"}
    ax.set_yticks(range(len(cats))[::-1], [f"{labels[c]}  (n={n})" for c, n in zip(cats, ns)])
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    style(ax)
    legend(fig)
    all1 = 100 * sum(r["hit_at_1"] == "yes" for r in ret) / len(ret)
    all4 = 100 * sum(r["hit_at_4"] == "yes" for r in ret) / len(ret)
    title(fig, "Retrieval: is the expected topic among the retrieved chunks?",
          f"Runs with an expected topic. Overall Hit@1 {all1:.0f}%, Hit@4 {all4:.0f}% (n={len(ret)}).")
    fig.savefig(f"{OUT}/retrieval_hits.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    rows = load()
    routing_chart(rows)
    latency_chart(rows)
    retrieval_chart(rows)
    print(f"Saved {OUT}/routing_accuracy.png, {OUT}/latency.png, {OUT}/retrieval_hits.png")
