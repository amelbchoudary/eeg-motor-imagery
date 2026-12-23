"""Step 4: a second model (tangent space), then a shuffled-label check on both.

Run from the repo root: python src/step4_tangent_and_shuffle.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from joblib import Parallel, delayed
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from data import load_trials
from step3_csp_lda import FMAX, FMIN, SUBJECT, split_sessions
from step3_csp_lda import build_model as build_csp_lda

N_SHUFFLES = 100
SEED = 42  # fixed, so the same shuffles come out every time
FIGURE = Path(__file__).resolve().parents[1] / "results/figures/step4_shuffled_labels.png"


def build_tangent():
    """Return the untrained covariance + tangent space + logistic regression pipeline."""
    # OAS shrinks each covariance matrix slightly towards a simple one, which
    # keeps it stable when estimated from a single 4 s trial.
    # TangentSpace learns its reference point, the average matrix, from the
    # training data. It must stay inside the Pipeline to avoid leakage.
    return make_pipeline(Covariances(estimator="oas"),
                         TangentSpace(metric="riemann"),
                         LogisticRegression(max_iter=1000))


# Both models with their default settings: nothing here was tuned on session 2.
MODELS = {"CSP + LDA": build_csp_lda,
          "Tangent space + LR": build_tangent}


def fit_and_score(build, X_train, y_train, X_test, y_test):
    """Train a fresh model and return its accuracy on the test trials."""
    mne.set_log_level("WARNING")  # parallel workers do not inherit this setting
    return build().fit(X_train, y_train).score(X_test, y_test)


def shuffled_scores(build, X_train, y_train, X_test, y_test):
    """Return N_SHUFFLES test accuracies, each after shuffling the training labels.

    The whole pipeline is trained again each time. The test labels stay correct,
    so any score reliably above 50% would mean that information is leaking.
    """
    rng = np.random.default_rng(SEED)  # same seed, so both models get equal shuffles
    shuffles = [rng.permutation(y_train) for _ in range(N_SHUFFLES)]
    # Four workers: faster, without taking over the whole computer.
    return np.array(Parallel(n_jobs=4)(
        delayed(fit_and_score)(build, X_train, y, X_test, y_test) for y in shuffles))


def run_checks(X_train, y_train, X_test, y_test):
    """Return {model name: (real accuracy, shuffled accuracies)} for both models."""
    data = (X_train, y_train, X_test, y_test)
    return {name: (fit_and_score(build, *data), shuffled_scores(build, *data))
            for name, build in MODELS.items()}


def print_results(results, n_test):
    """Print real accuracy next to the shuffled-label accuracies."""
    for name, (real, shuffled) in results.items():
        correct = round(real * n_test)
        ci = binomtest(correct, n_test).proportion_ci(method="wilson")
        # Adding 1 counts the real labelling as one of the possible orders, so
        # the p-value can never be exactly zero.
        p = (1 + np.sum(shuffled >= real)) / (1 + len(shuffled))
        print(name)
        print(f"  Real labels:     {correct}/{n_test} = {real:.1%}"
              f"  (95% interval {ci.low:.1%} to {ci.high:.1%})")
        print(f"  Shuffled labels: average {shuffled.mean():.1%} over {len(shuffled)} runs"
              f"  (lowest {shuffled.min():.1%}, highest {shuffled.max():.1%},"
              f" SD {shuffled.std(ddof=1):.1%})")
        print(f"  Shuffled runs at or above the real score: "
              f"{np.sum(shuffled >= real)} of {len(shuffled)}  (p = {p:.3f})\n")


def plot_results(results):
    """Draw the shuffled accuracies and the real one per model; return the figure."""
    fig, axes = plt.subplots(1, len(results), figsize=(12, 4.5), sharex=True,
                             sharey=True, layout="constrained")
    for ax, (name, (real, shuffled)) in zip(axes, results.items()):
        ax.hist(shuffled * 100, bins=np.arange(0, 101, 4), color="#a9b4c2",
                edgecolor="white", label="shuffled labels (100 runs)")
        ax.axvline(50, color="#555555", linestyle=":", linewidth=1.5,
                   label="guessing (50%)")
        ax.axvline(real * 100, color="#257de0", linewidth=2.5,
                   label="real labels")
        ax.annotate(f"{real:.1%}", (real * 100, 0.93), color="#191919", ha="left",
                    xycoords=("data", "axes fraction"), xytext=(6, 0),
                    textcoords="offset points")
        ax.set_title(f"{name}\naverage with shuffled labels: {shuffled.mean():.1%}",
                     fontsize=11, color="#191919")
        ax.set_xlabel("Accuracy on session 2 (%)", color="#555555")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Number of runs", color="#555555")
    axes[0].set_xlim(0, 100)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle(f"Subject {SUBJECT}: real accuracy against shuffled training labels")
    return fig


if __name__ == "__main__":
    epochs, labels, meta = load_trials(SUBJECT, fmin=FMIN, fmax=FMAX)
    data = split_sessions(epochs, labels, meta)
    results = run_checks(*data)
    print_results(results, n_test=len(data[3]))
    fig = plot_results(results)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130, facecolor="white")
    print(f"Figure saved: {FIGURE}")
