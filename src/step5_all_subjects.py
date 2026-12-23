"""Step 5: run both models on all 9 subjects and compare them.

Run from the repo root: python src/step5_all_subjects.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import PermutationMethod, wilcoxon

from data import load_trials
from step3_csp_lda import FMAX, FMIN, split_sessions
from step4_tangent_and_shuffle import MODELS, fit_and_score

SUBJECTS = range(1, 10)
RESULTS = Path(__file__).resolve().parents[1] / "results"
CSV = RESULTS / "step5_all_subjects.csv"
FIGURE = RESULTS / "figures/step5_all_subjects.png"


def score_subject(subject):
    """Train and test both models on one subject; return one row per model.

    Each subject gets their own models, trained on their session 1 and tested on
    their session 2. The settings are the ones from steps 3 and 4 for everyone:
    adjusting them per subject after seeing scores would inflate the results.
    """
    epochs, labels, meta = load_trials(subject, fmin=FMIN, fmax=FMAX)
    data = split_sessions(epochs, labels, meta)
    n_train, n_test = len(data[1]), len(data[3])
    rows = []
    for name, build in MODELS.items():
        accuracy = fit_and_score(build, *data)
        rows.append({"subject": subject, "model": name, "n_train": n_train,
                     "n_test": n_test, "n_correct": round(accuracy * n_test),
                     "accuracy": accuracy})
    return rows


def run_all_subjects():
    """Return a table with one row per subject and model."""
    # Three workers: faster, without filling the computer's memory.
    rows = Parallel(n_jobs=3)(delayed(score_subject)(s) for s in SUBJECTS)
    return pd.DataFrame([row for subject_rows in rows for row in subject_rows])


def accuracy_table(results):
    """Return accuracies with one row per subject and one column per model."""
    return results.pivot(index="subject", columns="model",
                         values="accuracy")[list(MODELS)]


def compare_models(results):
    """Run a two-sided Wilcoxon signed-rank test on the 9 paired accuracies."""
    table = accuracy_table(results)
    first, second = table.columns
    # Rounding removes floating point noise that could hide tied differences.
    difference = (table[second] - table[first]).round(10)
    # With only 9 pairs, go through all 2^9 sign combinations instead of using
    # a large-sample approximation. This also handles ties correctly.
    test = wilcoxon(difference, alternative="two-sided",
                    method=PermutationMethod(n_resamples=np.inf))
    return difference, test


def print_results(results):
    """Print the table, the averages and the comparison."""
    table = accuracy_table(results)
    difference, test = compare_models(results)
    first, second = table.columns
    shown = table.assign(difference=difference) * 100
    print("Accuracy on session 2 (%), difference in percentage points:\n")
    print(shown.round(1).to_string())
    print(f"\nMean:   {table[first].mean():.1%} and {table[second].mean():.1%}")
    print(f"Median: {table[first].median():.1%} and {table[second].median():.1%}")
    print(f"\n{second} minus {first}:")
    print(f"  higher for {np.sum(difference > 0)} subjects, lower for "
          f"{np.sum(difference < 0)}, equal for {np.sum(difference == 0)}")
    print(f"  mean {difference.mean() * 100:+.1f} points, "
          f"median {difference.median() * 100:+.1f} points")
    print(f"  Wilcoxon signed-rank test: W = {test.statistic:g}, "
          f"p = {test.pvalue:.3f} (two-sided, {len(difference)} subjects)")


def plot_results(results):
    """Draw one dot per subject per model, joined by subject; return the figure."""
    table = accuracy_table(results) * 100
    fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
    ax.axhline(50, color="#555555", linestyle=":", linewidth=1.5)
    ax.text(-0.42, 50.6, "guessing (50%)", color="#555555", fontsize=9)
    # A line joins the two scores of the same person, because the comparison is
    # made within each person, not between two separate groups.
    for values in table.to_numpy():
        ax.plot([0, 1], values, color="#c4c4c4", linewidth=1.2, zorder=1)
    for x, (name, color) in enumerate(zip(table.columns, ["#257de0", "#f47230"])):
        ax.scatter([x] * len(table), table[name], s=70, color=color,
                   edgecolor="white", linewidth=1.5, zorder=2)
        # Subject numbers beside the dots, nudged apart where scores are close.
        order = table[name].sort_values()
        last = -np.inf
        for subject, value in order.items():
            last = max(value, last + 2.0)
            ax.annotate(f"S{subject}", (x + (-0.06 if x == 0 else 0.06), last),
                        ha="right" if x == 0 else "left", va="center",
                        fontsize=9, color="#444444")
    ax.set_xticks([0, 1], table.columns, fontsize=11)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(40, 102)
    ax.set_ylabel("Accuracy on session 2 (%)", color="#555555")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Both models on all 9 subjects\n(one dot per subject, "
                 "lines join the same person)", fontsize=11, color="#191919")
    return fig


if __name__ == "__main__":
    results = run_all_subjects()
    RESULTS.mkdir(exist_ok=True)
    results.to_csv(CSV, index=False, float_format="%.4f")
    print_results(results)
    fig = plot_results(results)
    fig.savefig(FIGURE, dpi=130, facecolor="white")
    print(f"\nResults saved: {CSV}\nFigure saved:  {FIGURE}")
