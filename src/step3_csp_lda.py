"""Step 3: train CSP + LDA on session 1, test it once on session 2.

Run from the repo root: python src/step3_csp_lda.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.decoding import CSP
from scipy.stats import binomtest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline

from data import TEST_SESSION, TRAIN_SESSION, load_trials

SUBJECT = 1
FMIN, FMAX = 8.0, 30.0  # the mu and beta range, where the hand signal is expected
N_COMPONENTS = 6
CLASSES = ["left_hand", "right_hand"]
FIGURE = Path(__file__).resolve().parents[1] / "results/figures/step3_csp_patterns.png"


def split_sessions(epochs, labels, meta):
    """Return X_train, y_train, X_test, y_test, split by recording day."""
    X = epochs.get_data()
    train = (meta["session"] == TRAIN_SESSION).to_numpy()
    test = (meta["session"] == TEST_SESSION).to_numpy()
    return X[train], labels[train], X[test], labels[test]


def build_model():
    """Return the untrained CSP + LDA pipeline.

    CSP uses the labels, so it is a learned step. Inside a Pipeline, fit() only
    ever sees the training data, which prevents leakage from session 2.
    """
    # log=True returns log power, which is closer to the bell-shaped
    # distribution that LDA assumes.
    return make_pipeline(CSP(n_components=N_COMPONENTS, log=True),
                         LinearDiscriminantAnalysis())


def print_scores(model, X_train, y_train, X_test, y_test):
    """Print the session 2 accuracy, its uncertainty and the confusion matrix."""
    predicted = model.predict(X_test)
    correct = int((predicted == y_test).sum())
    # 144 test trials is a small sample, so show the uncertainty as well.
    ci = binomtest(correct, len(y_test)).proportion_ci(method="wilson")
    print(f"Trained on session 1: {len(y_train)} trials")
    print(f"Tested on session 2:  {len(y_test)} trials")
    print(f"\nTest accuracy: {correct}/{len(y_test)} = {correct / len(y_test):.1%}"
          f"  (95% interval {ci.low:.1%} to {ci.high:.1%})")
    print("Guessing:      50.0%")
    print(f"Accuracy on the training trials: {model.score(X_train, y_train):.1%}"
          "  (optimistic: the model has seen these)")
    print("\nSession 2, true class (rows) against predicted class (columns):")
    print(pd.DataFrame(confusion_matrix(y_test, predicted, labels=CLASSES),
                       index=CLASSES, columns=CLASSES))


def stronger_class(model, X_train, y_train):
    """Return, for each CSP component, the class in which its power is higher."""
    features = model[0].transform(X_train)
    left = features[y_train == "left_hand"].mean(axis=0)
    right = features[y_train == "right_hand"].mean(axis=0)
    return np.where(left > right, "left hand", "right hand")


def plot_patterns(model, info, stronger):
    """Draw the CSP patterns as scalp maps and return the figure."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    names = [n if n in ("C3", "Cz", "C4") else "" for n in info["ch_names"]]
    for i, ax in enumerate(axes.flat):
        pattern = model[0].patterns_[i]
        # The scale of a pattern is arbitrary, so set its largest value to 1.
        image, _ = mne.viz.plot_topomap(pattern / np.abs(pattern).max(), info,
                                        axes=ax, show=False, cmap="RdBu_r",
                                        vlim=(-1, 1), names=names,
                                        # Colour only near the sensors: further
                                        # out there is no measurement.
                                        extrapolate="local")
        for text in ax.texts:  # lift the labels off the sensor dots
            x, y = text.get_position()
            text.set_position((x, y + 0.009))
        ax.set_title(f"Component {i + 1}\nstronger when imagining {stronger[i]}",
                     fontsize=10)
    bar = fig.colorbar(image, ax=axes, shrink=0.6)
    bar.set_label("Relative strength (sign is arbitrary)")
    fig.suptitle(f"Subject {SUBJECT}: CSP patterns learned from session 1, "
                 f"{FMIN:.0f}-{FMAX:.0f} Hz\n(head seen from above, nose at the top)")
    return fig


if __name__ == "__main__":
    epochs, labels, meta = load_trials(SUBJECT, fmin=FMIN, fmax=FMAX)
    X_train, y_train, X_test, y_test = split_sessions(epochs, labels, meta)
    model = build_model().fit(X_train, y_train)
    print_scores(model, X_train, y_train, X_test, y_test)
    fig = plot_patterns(model, epochs.info, stronger_class(model, X_train, y_train))
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130, facecolor="white")
    print(f"\nFigure saved: {FIGURE}")
