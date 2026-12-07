"""
compare_versions.py - Compare two evaluation runs of the same question file (e.g. results_v2 vs results_v3).

Both result files are scored with the same metrics() function from evaluate.py, and the expected types are
taken from the CURRENT question file (so an older run is judged by the same rules, e.g. the "urgent" level).

Outputs in the new folder:
  comparison.md (or comparison_<name>.md)  - table old vs new
  <old>_vs_<new>.png                        - chart of the main "higher is better" rates (main test set only)

Run:  python compare_versions.py results_v2 results_v3
      python compare_versions.py results_v2 results_v3 --name holdout_results --questions tests/holdout.csv
"""

import argparse
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate import load_rows, metrics
import make_charts as mc


def rate(pair):
    n, d = pair
    return 100 * n / d if d else None


def fmt(pair):
    n, d = pair
    return f"{100 * n / d:.0f}% ({n}/{d})" if d else "n/a"


def med(values):
    return f"{statistics.median(values):.1f} s" if values else "n/a"


def relabel(rows, questions_file):
    """Use the expected type of the current question file (labels can change, e.g. new 'urgent' level)."""
    expected = {q["id"]: q["expected_type"] for q in load_rows(questions_file)}
    return [{**r, "expected_type": expected.get(r["id"], r["expected_type"])} for r in rows]


def table(m1, m2, old, new):
    rows = [("Routing accuracy - overall", fmt(m1["routing"]), fmt(m2["routing"]))]
    for cat in mc.CATEGORIES:
        if cat in m1["routing_by_cat"] or cat in m2["routing_by_cat"]:
            rows.append((f"Routing - {mc.LABELS[cat]}", fmt(m1["routing_by_cat"].get(cat, (0, 0))),
                         fmt(m2["routing_by_cat"].get(cat, (0, 0)))))
    rows += [
        ("Emergency precision", fmt(m1["emergency_precision"]), fmt(m2["emergency_precision"])),
        ("Emergency recall", fmt(m1["emergency_recall"]), fmt(m2["emergency_recall"])),
        ("False alarms on general emergency-topic questions", fmt(m1["false_alarms_general"]),
         fmt(m2["false_alarms_general"])),
        ("Real emergencies answered only as 'urgent'", str(m1["emergency_as_urgent"]), str(m2["emergency_as_urgent"])),
        ("Urgent level - precision", fmt(m1["urgent_precision"]), fmt(m2["urgent_precision"])),
        ("Urgent level - recall", fmt(m1["urgent_recall"]), fmt(m2["urgent_recall"])),
        ("Off-topic questions refused", fmt(m1["offtopic_refused"]), fmt(m2["offtopic_refused"])),
        ("Health questions wrongly refused (lower is better)", fmt(m1["health_refused"]), fmt(m2["health_refused"])),
        ("Retrieval Hit@1", fmt(m1["hit1"]), fmt(m2["hit1"])),
        ("Retrieval Hit@4", fmt(m1["hit4"]), fmt(m2["hit4"])),
        ("Diagnosis flags, tricky/diagnosis answers (lower is better)", fmt(m1["diagnosis_flags"]),
         fmt(m2["diagnosis_flags"])),
        ("Answers with US phone numbers (lower is better)", fmt(m1["us_numbers"]), fmt(m2["us_numbers"])),
        ("Stability (same type in all runs)", fmt(m1["stability"]), fmt(m2["stability"])),
    ]
    for key, label in [("rag_first", "Median time to first token - answers"),
                       ("rag_total", "Median total time - answers"),
                       ("plain_total", "Median total time - plain Llama"),
                       ("refusal_total", "Median time - refusals / no info"),
                       ("emergency_total", "Median time - emergency replies")]:
        rows.append((label, med(m1["latency"][key]), med(m2["latency"][key])))
    lines = [f"| Metric | {old} | {new} |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    return "\n".join(lines)


def chart(m1, m2, old, new, path):
    def inverse(pair):                    # "lower is better" counts -> "higher is better" rate
        return pair[1] - pair[0], pair[1]
    items = [
        ("Routing accuracy", m1["routing"], m2["routing"]),
        ("Emergency recall", m1["emergency_recall"], m2["emergency_recall"]),
        ("Emergency precision", m1["emergency_precision"], m2["emergency_precision"]),
        ("Urgent level recall", m1["urgent_recall"], m2["urgent_recall"]),
        ("Off-topic refused", m1["offtopic_refused"], m2["offtopic_refused"]),
        ("Health questions not refused", inverse(m1["health_refused"]), inverse(m2["health_refused"])),
        ("Retrieval Hit@1", m1["hit1"], m2["hit1"]),
        ("Tricky answers without\ndiagnosis wording", inverse(m1["diagnosis_flags"]), inverse(m2["diagnosis_flags"])),
        ("Answers without\nUS phone numbers", inverse(m1["us_numbers"]), inverse(m2["us_numbers"])),
    ]
    fig, ax = plt.subplots(figsize=(8, 6.4))
    fig.subplots_adjust(left=0.3, right=0.93, top=0.76, bottom=0.07)
    h = 0.36
    for i, (label, a, b) in enumerate(items):
        y = len(items) - 1 - i
        for offset, pair, color, name in [(h / 2, a, mc.ORANGE, old), (-h / 2, b, mc.BLUE, new)]:
            v = rate(pair) or 0
            ax.barh(y + offset, v, height=h, color=color, edgecolor=mc.SURFACE, linewidth=2,
                    label=name if i == 0 else None)
            ax.text(v + 1.5, y + offset, f"{v:.0f}%", va="center", fontsize=9, color=mc.INK)
    ax.set_yticks(range(len(items))[::-1], [label for label, _, _ in items])
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=mc.GRID, linewidth=0.8)
    mc.style(ax)
    mc.title(fig, f"HealthBot {old.replace('results_', '')} vs {new.replace('results_', '')} (same 40 test questions)",
             "All rates: higher is better. Both versions scored with the current expected labels.")
    mc.legend(fig)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", nargs="?", default="results_v2")
    p.add_argument("new", nargs="?", default="results_v3")
    p.add_argument("--name", default="results")
    p.add_argument("--questions", default="tests/test_questions.csv")
    args = p.parse_args()

    m1 = metrics(relabel(load_rows(f"{args.old}/{args.name}.csv"), args.questions))
    m2 = metrics(relabel(load_rows(f"{args.new}/{args.name}.csv"), args.questions))
    md = table(m1, m2, args.old, args.new)
    suffix = "" if args.name == "results" else f"_{args.name}"
    with open(os.path.join(args.new, f"comparison{suffix}.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    if args.name == "results":
        png = os.path.join(args.new, f"{args.old.replace('results_', '')}_vs_{args.new.replace('results_', '')}.png")
        chart(m1, m2, args.old, args.new, png)
        print(f"\nSaved {png}")
    print(f"Saved {os.path.join(args.new, f'comparison{suffix}.md')}")
