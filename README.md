# Neural Correlates of Emotion
## EEG-Based Classification of Affective Dimensions: Valence, Arousal, and Dominance

[![Paper Preprint](https://img.shields.io/badge/Zenodo-Paper%20Preprint-87CEEB?logo=zenodo)](https://doi.org/10.5281/zenodo.25057693)

---

**Author:** Shlok Khare | UC Davis | B.S. Cognitive Science & Computer Science, Minor Psychology

---

## What This Project Is

This project uses the DEAP dataset, a publicly available multimodal dataset containing 32-channel EEG recordings and peripheral physiological signals from 32 subjects watching music video stimuli, to build and evaluate a classification pipeline for emotional state across three affective dimensions: valence, arousal, and dominance. The scientific question is whether dominance acts as a separate neural axis alongside valence and arousal, which bears on the debate between Russell's (1980) two-axis circumplex model and Mehrabian and Russell's (1974) three-dimensional PAD model. The paper concludes that these data cannot settle the question. All conclusions are exploratory.

The pipeline extracts log-transformed Welch power spectral density features across four frequency bands (theta 4 to 8 Hz, alpha 8 to 13 Hz, beta 13 to 30 Hz, gamma 30 to 45 Hz) for all 32 EEG channels, plus three frontal alpha asymmetry features, which gives 131 EEG features (the peripheral channels add 8 trial mean features). SVM and Random Forest classifiers are trained independently per dimension under two evaluation regimes: leave one subject out (LOSO) cross subject generalization, and within subject 5 fold cross validation. Permutation importance is computed on held out test data. Shuffled label nulls and matched per band nulls test whether accuracies exceed chance, and split half reliability tests whether importance vectors are stable enough to compare across dimensions.

---

## Scientific Motivation

The circumplex model describes feelings with two dimensions, valence and arousal. The PAD model adds dominance, the sense of being in control of the situation. Whether dominance has its own neural footprint is still open, and brain recordings offer evidence that does not depend on how people describe their feelings. Frontal alpha asymmetry tracks approach and withdrawal motivation (Davidson, 1992), and beta and gamma power carry much of the information for EEG emotion classification (Zheng and Lu, 2015). Arousal and dominance have no comparably established EEG marker. If dominance needed its own axis, classifiers trained on each dimension would rely on different features, and importance vectors for valence and dominance would show little overlap. The paper tests this prediction and finds that the importance vectors are too unstable to carry it.

Emotion classification in AI systems typically relies on behavioral proxies: text, facial expression, and voice. These reflect the surface of emotional experience rather than the neural activity generating it. A system informed by the frequency-domain dynamics of the brain generating an emotion is categorically different from one inferring affect from downstream behavior.

---

## Paper

**Does Emotion Need a Third Dimension? Exploratory Evidence on Valence, Arousal, and Dominance in Oscillatory EEG Features**
Shlok Khare, UC Davis, 2026.

Published: [https://doi.org/10.5281/zenodo.25057693](https://doi.org/10.5281/zenodo.25057693)

---

## Dataset

**DEAP Dataset** (Koelstra et al., 2012)
- Source: [eecs.qmul.ac.uk/mmv/datasets/deap](http://www.eecs.qmul.ac.uk/mmv/datasets/deap) (free via registration)
- Format: Preprocessed Python `.dat` files (`s01.dat` through `s32.dat`)
- 32 subjects, 40 trials per subject, 40 channels (32 EEG + 8 peripheral), 8064 samples per trial at 128 Hz
- Labels: valence, arousal, dominance, liking (self-reported, 1–9 SAM scale per trial; values are used as stored, and some valence and arousal ratings fall below 1)
- Preprocessing by dataset authors: downsampled to 128 Hz, bandpass filtered 4–45 Hz, EOG artifact removed (muscle artifacts were not removed), common-reference averaged, segmented into 63-second epochs (3 s baseline + 60 s signal)

```
data/
├── s01.dat
├── s02.dat
│   ...
└── s32.dat
```

---

## Project Structure

```
eegec-deap/
├── data/                        # Raw .dat files (32 subjects)
├── src/
│   ├── loader.py                # Load .dat files, baseline correction, shape validation
│   ├── features.py              # Constants (FS, BANDS, ELECTRODE_REGIONS, FAA_PAIRS),
│   │                            #   Welch PSD extraction, FAA features, feature naming
│   └── models.py                # LOSO loop, within-subject CV, permutation importance,
│                                #   band ablation, shuffled-label null distributions
├── notebooks/
│   ├── 01_data.ipynb            # Data exploration and validation; saves raw arrays; rating distribution figure
│   ├── 02_features.ipynb        # Feature extraction and sanity checks; saves feature matrix
│   ├── 03_model.ipynb           # Main LOSO + within-subject CV + null distributions + LOSO SVM importance
│   └── 04_results.ipynb         # All paper figures, RQ-specific tests, stimulus confound check
├── paper/
│   ├── figures/                 # Final paper figures (300 dpi)
│   ├── paper.tex
│   └── paper.pdf
├── results/
│   ├── figures/                 # All generated figures
│   ├── null_checkpoints/        # Batched null distribution checkpoints
│   ├── loso_results.pkl
│   ├── within_subject.pkl
│   ├── svm_importance.pkl
│   ├── importance_agg.pkl
│   ├── importance_corr.pkl
│   ├── null_results.pkl
│   ├── X_features.npy           # (1280, 131) EEG feature matrix
│   ├── X_peripheral_features.npy
│   ├── y.npy                    # (1280, 4) label array
│   └── subject_ids.npy
├── README.md
└── roadmap.md
```

---

## Research Questions

Five research questions organized the analysis. Each is listed with its conclusion.

**RQ1:** Do EEG frequency bands contribute asymmetrically across affective dimensions in cross-subject classification?
*Suggestive, not established. Beta only (0.537, p=0.015) and gamma only (0.543, p=0.015) single band models exceed their matched per band null 95th percentiles (0.524 and 0.525) for cross subject valence classification, about four points above the 0.50 chance level. The adjusted p value is 0.030 within the four valence tests and 0.090 across all 12 band by dimension tests, so the result does not survive correction and could reflect facial muscle activity or shared stimuli. No band exceeds its null for arousal or dominance.*

**RQ2:** Does frontal alpha asymmetry function as a reliable valence discriminator under controlled conditions?
*Non-determinable on DEAP. The FAA only within subject SVM yields chance level valence accuracy (0.505, p=0.430). Direct Mann-Whitney U tests on raw FAA values show slightly negative mean effect sizes for all three electrode pairs, which gives no evidence for an effect in either direction. The stored valence ratings are low (median 3.08) and contain values below 1, so the FAA question is untested by DEAP and not refuted by it.*

**RQ3:** Does the generalization gap between within-subject and cross-subject accuracy differ systematically across affective dimensions?
*Non-determinable at N=32. Every gap is positive, but paired Wilcoxon tests on the SVM gaps find no reliable difference (arousal greater than valence, p=0.094, adjusted p=0.187; dominance greater than valence, p=0.250, adjusted p=0.250).*

**RQ4:** Do EEG and peripheral physiological channels contribute differentially per affective dimension?
*Directional only. EEG outperforms peripheral for valence (SVM: 0.525 vs. 0.495); peripheral outperforms EEG for arousal (SVM: 0.513 vs. 0.504). No comparison survives BH FDR correction across 18 paired tests (adjusted p of 0.69 or higher).*

**RQ5:** Are valence and dominance neurally dissociable in EEG oscillatory feature space, inconsistent with Russell's circumplex reduction?
*Inconclusive. The valence and dominance importance correlation is near zero in all four classifier conditions (range -0.040 to +0.040) and sits inside the shuffled label null, but the importance vectors are too unstable to make a near zero value informative (split half reliability is 0.054 or lower for RF and 0.14 to 0.22 for SVM). The data give no basis for calling dominance a separate axis. Arousal and dominance change sign across conditions and are treated as inconclusive.*

---

## Results

### Classification Accuracy (EEG-only)

| Regime | Model | Valence | Arousal | Dominance |
|--------|-------|---------|---------|-----------|
| Within-subject | SVM | 0.536 | 0.556 | 0.572 |
| Within-subject | RF  | 0.548 | 0.562 | 0.558 |
| LOSO           | SVM | 0.525 | 0.504 | 0.550 |
| LOSO           | RF  | 0.491 | 0.521 | 0.490 |

Binomial sign test (per-subject within-subject SVM): dominance 24/31 subjects above 0.50 (p=0.0017), arousal 22/32 (p=0.0251), valence 17/32 (p=0.430, not significant). These counts show how many subjects scored above 0.50, not how many scored significantly above chance. LOSO RF does not exceed the shuffled-label null for any target (null p95: valence 0.534, arousal 0.529, dominance 0.527).

### Primary Findings

**Finding 1 (RQ1, suggestive):** Beta only and gamma only single band models exceed matched per band null distributions for cross subject valence classification (both p=0.015), but the result does not survive correction across all 12 tests (adjusted p=0.090). The full 131 feature model (0.491) scores below both single band valence models, although theta only (0.495) and alpha only (0.504) models are also near chance, so weak features may dilute the forest.

**Finding 2 (RQ5, inconclusive):** The valence and dominance importance correlation is near zero under four classifier conditions, but split half reliability of the importance vectors is close to zero for RF and weak for SVM. Importance based claims about dimensional structure are therefore unsupported at this accuracy, and the data give no basis for calling dominance a separate axis. This reliability result is the most reusable finding of the paper.

**Finding 3:** Dominance is classified above chance within most individuals under random folds (highest within subject SVM accuracy, 24/31 subjects above 0.50), while cross subject accuracy is mixed (LOSO SVM 0.550, LOSO RF 0.490). The gap comparisons cannot confirm that dominance differs from valence or arousal in this respect.

**Finding 4:** LOSO RF does not exceed the shuffled label null for any affective target, so the full models are indistinguishable from chance across participants. Within subject folds were random, so slow drift in the signal or in the ratings could contribute to within subject accuracy, which the study did not test.

---

## Notes on This Version

This README describes paper v2 (Zenodo, 10.5281/zenodo.25057693), which replaces the earlier preprint (10.5281/zenodo.20108739). Earlier versions of this README described the results as evidence for neural dissociability and as formally established band effects. Paper v2 uses more cautious language, and this README now matches it. The RQ1 p values changed from 0.010 to 0.015 after switching to the tie inclusive permutation formula (b+1)/(m+1).

Known caveats and possible mishaps:
- Notebooks 01 and 04 now hold their figure code inline and were edited after their last full execution. They have not been re run since editing, so run the notebooks in order (01 to 04) before relying on their printed outputs.
- Random forests used 150 trees for the main results and 50 trees for the shuffled label and matched per band nulls.
- Within subject folds use shuffled stratified splitting (random_state=42), so neighboring trials from one session can fall in both training and test sets.
- Notebook 04 contains a Russell simulation (cells 30 to 33) that the paper does not report. Its printed LOSO RF valence and dominance correlation (-0.039) differs slightly from the paper's table value (-0.036).
- Notebook 04's gap cell prints a dominance LOSO SVM accuracy of 0.537 and a gap of +0.035 because it uses the 31 subjects with within subject dominance results. The LOSO row in the table above (0.550) uses all 32.
- Valence and arousal ratings include values below 1 (110 and 53 trials) as stored in the distributed DEAP files. The saved labels match the raw files exactly.
- The paper/ and results/ folders are kept locally and are not part of this repository. data/ is not included either, since DEAP is distributed on registration.

---

## Dependencies

```
numpy
scipy
scikit-learn
mne
matplotlib
joblib
tqdm
pickle (stdlib)
jupyter
```

---

## Citation

If you use this code or build on this work, please cite:

```
Khare, S. (2026). Neural Correlates of Emotion
Does Emotion Need a Third Dimension? Exploratory Evidence on Valence, Arousal, and Dominance in Oscillatory EEG Features. University of California, Davis. Zenodo. https://doi.org/10.5281/zenodo.25057693
https://github.com/shlokye16/eegec-deap
```
