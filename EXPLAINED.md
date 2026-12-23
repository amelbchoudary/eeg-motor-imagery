# Explained

One section per step: what the code does, why, and how to read the output.

## Step 0: Project setup

**What it does.** Creates the folders and project files. There is no analysis
code yet, so there are no results.

| Path | Purpose |
|---|---|
| `requirements.txt` | The exact package versions |
| `src/` | Python code, added step by step |
| `results/figures/` | Plots produced by the code |
| `README.md` | Empty for now |

**Why.**

- *Pinned versions:* filter defaults and data loading can change between
  releases, which can change the scores.
- *Data stays out of git:* it is large, and MOABB can download it again.
- *Train on session 1, test on session 2:* EEG changes from day to day, for
  example because the cap sits slightly differently. Mixing the sessions would
  hide that and make the score look better than it would be on a new day.

**How to read the output.** `pip install --dry-run -r requirements.txt` checks
the requirements without installing anything. If every line says "Requirement
already satisfied", the environment matches the file.

## Step 1: Load subject 1 and look at raw trials

Run `python src/step1_explore.py`.

**What it does.** `src/data.py` loads the left/right hand trials.
`src/step1_explore.py` prints the counts and plots the first five session 1
trials at three electrodes. Nothing is learned from the data yet.

**Words to know.**

- *Channel:* one electrode on the scalp. Its signal is a voltage over time,
  measured against a reference electrode, in microvolts (µV, millionths of a volt).
- *Trial* or *epoch:* the piece of recording around one task. Here it is the
  4 seconds after an arrow (the *cue*) tells the person which hand to imagine.
- *C3, Cz, C4:* electrodes over the motor cortex: left side, middle, right side.
  Each hand is controlled mainly by the opposite side of the brain, so C3 relates
  mostly to the right hand and C4 to the left.

**Why.**

- *No filter:* MOABB applies an 8-32 Hz filter by default. We turn it off to see
  the signal as published. The recording hardware had already limited it to
  0.5-100 Hz and removed 50 Hz mains noise, so "raw" means no filtering by us.
- *First five trials of session 1:* not hand-picked, and session 2 stays unseen.
- *Same y-axis everywhere:* heights can be compared between panels.

**How to read the output.**

- 288 trials: 144 per session, with 72 left and 72 right in each. The classes are
  balanced, so guessing gives 50% accuracy.
- 22 channels and 1001 samples per trial: 4 seconds at 250 samples per second,
  plus the end point.
- In `results/figures/step1_raw_trials.png`, each column is a trial and each row
  an electrode. Blue is left hand, orange is right hand. Time 0 is the cue.
- The plotted signals stay between about -39 and +42 µV.
- The three rows look alike within a trial. Neighbouring electrodes pick up many
  of the same sources, because the skull blurs the signal, and they share a reference.
- You cannot tell left from right by eye, and that is expected. The useful clue is
  usually a drop in the strength of rhythms at about 8-30 Hz over the side opposite
  the imagined hand. It is small, varies between trials, and is hidden here
  under larger slow waves.

**Notebook version.** `notebooks/eeg_motor_imagery.ipynb` covers every step briefly,
with the code, output and plots together. It loads the data through `src/data.py`, so
both versions use the same trials.

## Step 2: Compare the rhythms at C3 and C4

Run `python src/step2_spectrum.py`, or see
section 2 of `notebooks/eeg_motor_imagery.ipynb`.

**What it does.** Loads subject 1 with a 4-38 Hz filter, computes the power
spectrum of each session 1 trial, and plots the average for left and right hand
trials at C3 and C4.

**Words to know.**

- *Power spectrum:* how strong the signal is at each frequency.
- *Mu rhythm:* about 8-12 Hz, over the motor cortex, strongest at rest.
- *Beta rhythm:* about 13-30 Hz, also linked to movement.
- *Event-related desynchronization (ERD):* the drop in these rhythms when a brain
  area becomes active, because its cells stop working in time with each other.

**Why.**

- *4-38 Hz:* keeps mu and beta with some margin, and removes the slow waves that
  hid them in step 1.
- *Session 1 only:* this plot can influence later choices, so session 2 stays unseen.
- *Welch's method:* averages overlapping 2-second windows for a steadier curve.
- *Decibels:* a log scale, so the weaker beta range is still visible.

**How to read the output.**

- `results/figures/step2_spectrum.png` has one panel per electrode. Blue solid is
  left hand (72 trials), orange dashed is right hand (72 trials).
- The pale bands are the standard error of each average. Where they overlap, be
  careful about calling the lines different.
- The textbook expectation is a lower orange line at C3 and a lower blue line at
  C4, in the mu and beta ranges. One person may not show it clearly.
- The steep drops at both ends come from the filter.

## Step 3: CSP + LDA, trained on session 1 and tested on session 2

Run `python src/step3_csp_lda.py`, or see
section 3 of `notebooks/eeg_motor_imagery.ipynb`.

**What it does.** Filters subject 1 to 8-30 Hz, trains CSP (6 components) and LDA
on session 1, scores the model on session 2, and draws the CSP patterns.

**Words to know.**

- *CSP (Common Spatial Patterns):* finds mixes of the 22 channels whose power is
  high for one class and low for the other. Each mix is a *component*.
- *LDA (Linear Discriminant Analysis):* a linear classifier, used here on the log
  power of the 6 components.
- *Pattern* or *scalp map:* how strongly a component shows up at each electrode.

**Why.**

- *8-30 Hz:* covers mu and beta, where the hand signal is expected.
- *CSP inside a Pipeline:* CSP learns from the labels, so fitting it on all the data
  would leak session 2 into training.
- *Settings fixed in advance:* nothing was tuned on session 2.

**How to read the output.**

- Session 2 accuracy is 119/144 = 82.6% (95% interval 75.6% to 88.0%). Guessing
  gives 50%. The 89.6% on training trials is optimistic, because the model saw them.
- All 72 left trials are correct, but 25 of 72 right trials are called left. A shift
  in signal strength between the days is a likely cause; we have not tested this.
- In `results/figures/step3_csp_patterns.png`, look at where the colour is strong,
  not whether it is red or blue: the sign is arbitrary.
- Component 2 is centred on C3 and is weaker for the right hand. Component 4 is
  strongest at C4 and is weaker for the left hand. That matches the expected drop
  on the side opposite the imagined hand.
- This is one subject, so it says nothing yet about people in general.

## Step 4: Tangent space model and shuffled-label check

Run `python src/step4_tangent_and_shuffle.py`
(about a minute), or see section 4 of `notebooks/eeg_motor_imagery.ipynb`.

**What it does.** Trains a second model on the same 8-30 Hz data and the same split
as step 3. Then, for both models, it shuffles the session 1 labels 100 times,
retrains, and scores each run on session 2 with its correct labels.

**Words to know.**

- *Covariance matrix:* a 22 x 22 table per trial, showing how strong each channel is
  and how channels vary together.
- *Tangent space:* covariance matrices lie on a curved surface. This step flattens
  the area around their average, so that an ordinary classifier can be used. Each
  trial becomes 253 numbers.
- *Leakage:* information about the test data slipping into training.

**Why.**

- *Everything in a Pipeline:* the tangent space learns its reference point, the
  average matrix, from the data, so it is fitted on session 1 only.
- *Default settings:* nothing was tuned on session 2.
- *Shuffled labels:* there is nothing real to learn, so the average should be about
  50%. A clearly higher average would suggest leakage or a bug.

**How to read the output.**

| Model | Real labels | Shuffled labels, average of 100 | Shuffled range |
|---|---|---|---|
| CSP + LDA | 119/144 = 82.6% | 48.1% | 21.5% to 75.7% |
| Tangent space + LR | 127/144 = 88.2% | 49.7% | 25.7% to 72.2% |

- No shuffled run reached the real score, for either model (p = 0.010, the smallest
  value possible with 100 shuffles).
- Single shuffled runs vary a lot. The two classes form real groups, so a random
  boundary sometimes separates them well by luck, or backwards. Look at the average.
- The 8-trial gap between the models is small for one subject, so it does not show
  that one model is better.
- The check does not rule out everything. For example, eye or muscle movements that
  differ between left and right trials would still pass it.

## Step 5: Both models on all 9 subjects

Run `python src/step5_all_subjects.py`, or see
section 5 of `notebooks/eeg_motor_imagery.ipynb`. The first run downloads the other
subjects' data (about 670 MB).

**What it does.** For each subject, trains both models on their session 1 and tests
on their session 2, with the settings from steps 3 and 4. It saves
`results/step5_all_subjects.csv`, plots every score, and compares the models with a
Wilcoxon signed-rank test.

**Why.**

- *Separate models per subject:* EEG patterns differ between people.
- *Identical settings:* tuning per subject after seeing scores would inflate them.
- *Wilcoxon signed-rank test:* compares the two scores of the same person, and does
  not assume that the differences follow a bell curve. With 9 subjects we use the
  exact version, which goes through every combination of signs.

**How to read the output.**

| | CSP + LDA | Tangent space + LR |
|---|---|---|
| Mean accuracy | 75.7% | 76.7% |
| Median accuracy | 72.2% | 75.7% |
| Lowest to highest | 59.0% to 95.1% | 56.9% to 97.2% |

- The tangent space model is higher for 5 subjects, lower for 3 and equal for 1.
  W = 14, p = 0.641: no evidence that either model is better.
- That does not prove they are equal. Nine subjects can only reveal a large,
  consistent difference.
- Subjects differ far more than the models do.
- All 18 scores are above 50%, but the lowest are weak evidence. 82/144 (56.9%) is
  within what guessing could give. The shuffle check was run on subject 1 only.
