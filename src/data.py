"""Load left/right hand motor imagery trials from BNCI2014_001 through MOABB."""

import warnings

import mne
from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery

# MOABB's names for the two recording days. Defined once so that the
# train/test split cannot drift between scripts.
TRAIN_SESSION = "0train"  # session 1: the only data we may learn or tune on
TEST_SESSION = "1test"  # session 2: kept for the final test


def load_trials(subject, fmin=None, fmax=None):
    """Return all left/right hand trials of one subject.

    Parameters
    ----------
    subject : int
        Subject number, 1 to 9.
    fmin, fmax : float or None
        Band-pass limits in Hz. None means no filter. MOABB would otherwise
        apply 8-32 Hz silently, so we make the unfiltered signal the default
        and any filtering a visible choice.

    Returns
    -------
    epochs : mne.BaseEpochs
        The trials ("epochs" in EEG vocabulary), in volts.
    labels : numpy.ndarray of str
        "left_hand" or "right_hand" for each trial.
    meta : pandas.DataFrame
        Subject, session and run of each trial. The session column is what
        lets us keep training and test data apart.
    """
    # Hide only the routine log messages and a known deprecation notice, so
    # that any unexpected warning still shows up.
    mne.set_log_level("WARNING")
    warnings.filterwarnings("ignore", message="Montage name", category=FutureWarning)

    paradigm = LeftRightImagery(fmin=fmin, fmax=fmax)
    return paradigm.get_data(BNCI2014_001(), subjects=[subject], return_epochs=True)
