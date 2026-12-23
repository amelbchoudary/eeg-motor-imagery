"""Step 1: count subject 1's trials and plot five of them, unfiltered.

Run from the repo root: python src/step1_explore.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files without needing a display
import matplotlib.pyplot as plt
import pandas as pd

from data import TRAIN_SESSION, load_trials

SUBJECT = 1
N_TRIALS = 5
# C3 sits over the left motor cortex, C4 over the right, Cz on the midline.
CHANNELS = ["C3", "Cz", "C4"]
CUE_TIME = 2.0  # the arrow appears 2 s into each trial
COLORS = {"left_hand": "#257de0", "right_hand": "#f47230"}
FIGURE = Path(__file__).resolve().parents[1] / "results/figures/step1_raw_trials.png"


def print_summary(epochs, labels, meta):
    """Print the size of the dataset and its class balance."""
    print(f"Subject:  {SUBJECT}")
    print(f"Trials:   {len(epochs)}")
    print(f"Channels: {len(epochs.ch_names)}  {', '.join(epochs.ch_names)}")
    print(f"Sessions: {meta['session'].nunique()}  {', '.join(meta['session'].unique())}")
    print(f"Samples:  {len(epochs.times)} per trial at {epochs.info['sfreq']:.0f} Hz")
    # Balance matters: with equal classes, chance accuracy is 50%.
    print("\nTrials per class and session:")
    print(pd.crosstab(meta["session"].to_numpy(), labels,
                      rownames=["session"], colnames=["class"], margins=True,
                      margins_name="total"))


def plot_raw_trials(epochs, labels, meta):
    """Plot the first five session 1 trials, one column each."""
    # Session 1 only: looking at session 2 could influence later choices.
    # The first five, not a hand-picked five, so the picture is honest.
    index = [i for i, s in enumerate(meta["session"]) if s == TRAIN_SESSION][:N_TRIALS]
    signal = epochs[index].get_data(picks=CHANNELS) * 1e6  # volts to microvolts
    seconds = epochs.times - CUE_TIME  # so that 0 is the moment of the cue

    # One shared y-axis, so heights can be compared between all panels.
    fig, axes = plt.subplots(len(CHANNELS), N_TRIALS, figsize=(15, 6.5),
                             sharex=True, sharey=True, layout="constrained")
    for col, trial in enumerate(index):
        label = labels[trial]
        for row, channel in enumerate(CHANNELS):
            ax = axes[row, col]
            ax.plot(seconds, signal[col, row], color=COLORS[label], linewidth=0.9)
            ax.axhline(0, color="#d0d0d0", linewidth=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#d0d0d0")
            ax.tick_params(colors="#666666")
            if col == 0:
                ax.set_ylabel(f"{channel}\n(µV)", color="#191919")
        axes[0, col].set_title(f"Trial {col + 1}: {label.replace('_', ' ')}",
                               color="#191919", fontsize=11)
        axes[-1, col].set_xlabel("Seconds after cue", color="#666666")
    axes[0, 0].set_xlim(0, 4)
    axes[0, 0].set_xticks(range(5))
    fig.suptitle(f"Subject {SUBJECT}, session 1: first {N_TRIALS} left/right trials, "
                 "no filter applied", color="#191919", fontsize=13)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130, facecolor="white")
    plt.close(fig)
    print(f"\nTrials plotted: {', '.join(labels[index])}")
    print(f"Range in plot:  {signal.min():.1f} to {signal.max():.1f} µV")
    print(f"Figure saved:   {FIGURE}")


if __name__ == "__main__":
    epochs, labels, meta = load_trials(SUBJECT)
    print_summary(epochs, labels, meta)
    plot_raw_trials(epochs, labels, meta)
