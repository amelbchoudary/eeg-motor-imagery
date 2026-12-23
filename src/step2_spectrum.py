"""Step 2: compare the power spectrum of left and right hand trials at C3 and C4.

Run from the repo root: python src/step2_spectrum.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data import TRAIN_SESSION, load_trials

SUBJECT = 1
# 4-38 Hz keeps the mu and beta rhythms with some margin on each side, and
# removes the slow waves that dominated the raw plot in step 1.
FMIN, FMAX = 4.0, 38.0
CHANNELS = ["C3", "C4"]
BANDS = {"mu": (8, 12), "beta": (13, 30)}
COLORS = {"left_hand": "#257de0", "right_hand": "#f47230"}
FIGURE = Path(__file__).resolve().parents[1] / "results/figures/step2_spectrum.png"


def compute_spectra(epochs, labels, meta):
    """Return frequencies and the spectrum of every session 1 trial in dB.

    Returns
    -------
    freqs : numpy.ndarray, shape (n_freqs,)
    power_db : numpy.ndarray, shape (n_trials, n_channels, n_freqs)
        Decibels relative to 1 µV²/Hz, channels in the order of CHANNELS.
    train_labels : numpy.ndarray of str, shape (n_trials,)
    """
    # Session 1 only: what we see here will shape later choices, so looking at
    # session 2 would leak information about the test data.
    train = (meta["session"] == TRAIN_SESSION).to_numpy()
    sfreq = epochs.info["sfreq"]
    # Welch's method averages the spectra of overlapping 2 s windows. That gives
    # a steadier curve than one 4 s window, and still resolves 0.5 Hz steps.
    spectrum = epochs[train].compute_psd(
        method="welch", fmin=FMIN, fmax=FMAX, picks=CHANNELS,
        n_fft=int(2 * sfreq), n_overlap=int(sfreq), window="hann")
    power, freqs = spectrum.get_data(picks=CHANNELS, return_freqs=True)
    # V² to µV², then decibels: power falls steeply with frequency, and a log
    # scale keeps the weaker beta range visible.
    return freqs, 10 * np.log10(power * 1e12), labels[train]


def plot_spectra(freqs, power_db, train_labels):
    """Plot the mean spectrum per class at each channel and return the figure."""
    fig, axes = plt.subplots(1, len(CHANNELS), figsize=(12, 4.8),
                             sharex=True, sharey=True, layout="constrained")
    for col, channel in enumerate(CHANNELS):
        ax = axes[col]
        for name, (low, high) in BANDS.items():
            ax.axvspan(low, high, color="#f0f0f0", zorder=0, linewidth=0)
            ax.text((low + high) / 2, 0.98, f"{name}\n{low}-{high} Hz", ha="center",
                    va="top", color="#555555", fontsize=9,
                    transform=ax.get_xaxis_transform())
        for label, style in (("left_hand", "-"), ("right_hand", "--")):
            trials = power_db[train_labels == label, col]
            mean = trials.mean(axis=0)
            # Standard error: how uncertain the average is, given the spread
            # between trials. Without it, tiny gaps would look meaningful.
            error = trials.std(axis=0, ddof=1) / np.sqrt(len(trials))
            ax.plot(freqs, mean, style, color=COLORS[label], linewidth=2,
                    label=f"imagining {label.replace('_', ' ')}")
            ax.fill_between(freqs, mean - error, mean + error,
                            color=COLORS[label], alpha=0.2, linewidth=0)
        side = "left" if channel == "C3" else "right"
        ax.set_title(f"{channel} ({side} side of the head)", color="#191919")
        ax.set_xlabel("Frequency (Hz)", color="#555555")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#d0d0d0")
        ax.tick_params(colors="#666666")
    axes[0].set_ylabel("Power (dB, relative to 1 µV²/Hz)", color="#555555")
    axes[0].set_xlim(FMIN, FMAX)
    axes[0].margins(y=0.15)
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle(f"Subject {SUBJECT}, session 1: average power spectrum, "
                 f"{FMIN:.0f}-{FMAX:.0f} Hz filter", color="#191919")
    return fig


if __name__ == "__main__":
    epochs, labels, meta = load_trials(SUBJECT, fmin=FMIN, fmax=FMAX)
    freqs, power_db, train_labels = compute_spectra(epochs, labels, meta)
    for label in COLORS:
        print(f"{label}: {np.sum(train_labels == label)} trials")
    print(f"Frequencies: {freqs[0]:.1f} to {freqs[-1]:.1f} Hz in steps of "
          f"{freqs[1] - freqs[0]:.1f} Hz")
    fig = plot_spectra(freqs, power_db, train_labels)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=130, facecolor="white")
    print(f"Figure saved: {FIGURE}")
