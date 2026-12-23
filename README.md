# EEG motor imagery: left vs right hand

## Question

Can we tell from EEG (voltages recorded on the scalp) whether a person is
imagining moving their left or right hand, on a different day from the one the
model was trained on? And does either of two standard methods do it better?

## Data

- **Dataset:** BNCI2014_001, also known as BCI Competition IV dataset 2a, loaded
  through [MOABB](https://moabb.neurotechx.com).
- **Content:** 9 healthy people, each recorded on two days, with 22 EEG channels at
  250 Hz. Each trial has 4 seconds of imagined movement after an arrow cue.
- **Used here:** left and right hand trials only. The dataset also contains feet and
  tongue trials.
- **Size:** 144 training and 144 test trials per person.

![Timeline of one trial: beep and fixation cross, cue at 2 s, motor imagery until 6 s, then a break](docs/images/tangermann2012_fig16_trial_timing.jpg)

*One trial. The arrow (cue) appears at 2 s and the person imagines the movement until
6 s. We use the part from 2 s to 6 s.*

![Positions of the 22 EEG electrodes on the head and the 3 eye electrodes](docs/images/tangermann2012_fig17_electrodes.jpg)

*Left: the 22 EEG electrodes, seen from above with the nose at the top. C3 and C4 lie
over the left and right motor cortex. Right: the 3 electrodes that record eye
movements, which we do not use.*

*Both images are Figures 16 and 17 of Tangermann et al. (2012), © the authors, unchanged,
used under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).*

**Citation:** Tangermann, M., Müller, K.-R., Aertsen, A., et al. (2012). Review of
the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55.
<https://doi.org/10.3389/fnins.2012.00055>

## Method

1. **Filter** to 8-30 Hz. This covers the mu and beta rhythms, which usually weaken
   over the side of the brain opposite the imagined hand.
2. **Split by day:** train on session 1, test on session 2. Each person gets their own
   models.
3. **Train two models** with identical settings for everyone:
   - **CSP + LDA:** Common Spatial Patterns finds 6 mixes of channels whose power
     differs between the hands. Linear Discriminant Analysis then classifies them.
   - **Tangent space + LR:** describes each trial by its channel covariance matrix,
     maps the matrices to a flat space, and applies logistic regression.
4. **Compare** the models with a two-sided exact Wilcoxon signed-rank test on the 9
   pairs of accuracies.

Every learned step is fitted on session 1 only, inside a scikit-learn Pipeline.
Nothing was tuned on session 2. As a further check, we shuffled the training labels
for subject 1: average accuracy fell to about chance for both models, as it should.

## Main figure

![Accuracy of both models for each of the 9 subjects, with a line at 50%](results/figures/step5_all_subjects.png)

*One dot per person per model. Lines join the same person. The dotted line is
guessing (50%).*

## Results

Accuracy on session 2, from
[`results/step5_all_subjects.csv`](results/step5_all_subjects.csv):

| Subject | CSP + LDA | Tangent space + LR |
|---|---|---|
| 1 | 82.6% | 88.2% |
| 2 | 61.1% | 59.7% |
| 3 | 91.0% | 95.8% |
| 4 | 64.6% | 75.7% |
| 5 | 59.0% | 59.0% |
| 6 | 62.5% | 72.9% |
| 7 | 72.2% | 56.9% |
| 8 | 95.1% | 97.2% |
| 9 | 93.1% | 84.7% |
| **Mean** | **75.7%** | **76.7%** |
| **Median** | **72.2%** | **75.7%** |

- **Both models beat guessing on average**, but the scores vary widely between
  people, from 56.9% to 97.2%.
- **There is no evidence that either model is better.** Tangent space + LR scored
  higher for 5 people, lower for 3 and the same for 1 (Wilcoxon W = 14, p = 0.64).
  This does not show that the models are equal.

## Limitations

- **Few people.** With 9 subjects, the test can only detect a large, consistent
  difference between the models.
- **Some scores are close to chance.** With 144 test trials, the lowest score (56.9%)
  is within what guessing could produce.
- **The label-shuffling check covers subject 1 only.**
- **Eye and muscle activity was not removed.** It could contribute to the scores if it
  differs between left and right trials.
- **One change of day, one direction.** We did not test longer gaps or more sessions.
- **No transfer between people.** Each model needs training data from its own user.
- **Offline analysis.** Trials were cut at known cue times. A real-time system would
  also have to detect when someone is imagining a movement.

## How to run

You need Python 3.12 or newer. Run everything from the repo root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/step5_all_subjects.py   # main results, CSV and figure
```

The first run downloads the data (several hundred MB) to `~/mne_data`.

| File | What it does |
|---|---|
| `src/data.py` | Loads the trials |
| `src/step1_explore.py` | Counts and plots raw trials |
| `src/step2_spectrum.py` | Compares rhythm strength at C3 and C4 |
| `src/step3_csp_lda.py` | CSP + LDA on subject 1, with scalp maps |
| `src/step4_tangent_and_shuffle.py` | Second model and the label-shuffling check |
| `src/step5_all_subjects.py` | Both models on all subjects |
| [`notebooks/eeg_motor_imagery.ipynb`](notebooks/eeg_motor_imagery.ipynb) | Overview with basic explanations and output: start here |
| `EXPLAINED.md` | What each step does, why, and how to read it |

To run the notebook, open it in Jupyter or VS Code and select this environment as the
kernel.

## Next steps

- Run the label-shuffling check on all 9 subjects.
- Test whether eye movements alone can predict the hand, using the eye channels
  recorded with the dataset.
- Correct for the shift between days, for example by re-centring each session's
  covariance matrices without using labels.
- Train on some people and test on others.
- Repeat the comparison on a larger dataset.
