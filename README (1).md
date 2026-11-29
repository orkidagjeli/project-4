# Project 4, Team D: what digit is it?

**Team:** Orkida Gjeli, Reina Qose
**Dataset:** scikit-learn `load_digits`, 1,797 handwritten digits as 8 x 8 images (64 pixel columns, values 0 to 16), target = the digit 0 to 9.
**Question:** with ten classes and pixels instead of named columns, when does a straight boundary stop being enough, and which digits do the models confuse?

## Result in one paragraph

An RBF-kernel SVM reaches a test **macro F1 of 0.989 (give or take 0.011)**. The baseline, which labels an image by the nearest average image of each digit, scores **0.876 (give or take 0.032)** on the same test set. The improvement is **0.113 macro F1 (give or take 0.032)**, so the model clearly beats the baseline by more than test-set noise. "Give or take" is half the width of a 95% bootstrap interval (2,000 resamples of the 360 test images).

## What is in this folder

```
project-4/
├── data/raw/digits.csv   the dataset, cached once so everything runs offline
├── notebook.ipynb        the full record: every phase, decisions written in markdown
├── poster.pdf            the one-page, landscape summary
├── make_poster.py        optional: the script that draws the poster from the same data and seeds
└── README.md             this file
```

## How to run it

Python 3 with `scikit-learn`, `pandas`, `numpy`, `matplotlib` and `jupyter`. The notebook was run with scikit-learn 1.9.1.

1. Open a terminal **in the `project-4` folder** (the notebook uses the relative path `data/raw/digits.csv`).
2. Run `jupyter nbconvert --to notebook --execute --inplace notebook.ipynb`, or open it and choose "Run all".

It runs top to bottom with the wifi off and a fixed seed (42). The optional `python make_poster.py` rebuilds `poster.pdf`.

## What we did, phase by phase

| Phase | What we did |
|---|---|
| 0. Load and look | Cached the data, wrote the data contract and checked each line with assertions (shape, no missing values, range 0 to 16, ten classes). Classes are balanced; three pixel columns are always zero; no duplicate rows. |
| 1. Split | One stratified 80/20 split, seed 42, before any modelling. Checked that no identical image appears on both sides. |
| 2. Baselines | Scored the same way as every model: macro F1, 5-fold stratified cross-validation on the training set. "Always guess one digit" scores 0.02. The real baseline, `NearestCentroid` (nearest average image), scores 0.909 (+/- 0.010). |
| 3. Models | A plain linear model (logistic regression) and one with more to tune (SVM, RBF kernel). Pixels are divided by 16, a fixed constant, so nothing is learned from the test set. |
| 4. Tune | Grid search with cross-validation on the training set only: `C` for the linear model, `C` and `gamma` for the SVM. Cross-validated macro F1 is about 0.968 for the linear model and 0.991 for the SVM. |
| 5. Test, once | Final model refit on the training set and scored on the test set one time, next to the baseline, with bootstrap ranges (result above). |
| 6. Explain | Confusion matrix, per-digit recall, misclassified images, a stress test, and a shift-augmentation experiment (below). |

## What we found

- **Failures.** The SVM made only 4 mistakes on 360 test images: two 8s read as 1, a 9 read as 7, a 6 read as 8. In the 8s a thick dark stem dominates and the loops are thin, so the image looks like a 1. At 8 x 8 resolution the loop that separates these digits is a pixel or two wide. We also show the 13 errors the model makes under cross-validation on the training set, so there are enough cases to study without opening the test set again.
- **Baseline weakness.** The average-image rule is much worse on the digit 1 (recall about 0.61), because the average 1 is a thin line and thick or slanted 1s sit closer to other digits' averages.
- **What did not work.** Per-pixel `StandardScaler` dropped the SVM from 0.99 to 0.64 (rare border pixels get blown up into noise). It also made the baseline slightly worse. Very large `C` and `gamma` memorise the training images (0.991 to 0.980).
- **Linear versus kernel.** The linear model reaches 0.968 and the SVM 0.991 in cross-validation. The weight maps of the linear model show simple templates (a ring for 0, a thin vertical stroke for 1) but cannot express "loop open or shut", which is where the 8, 9 and 6 trouble lies.

## Limitations we checked, not ignored

- **Same writers on both sides.** The images come from a few dozen writers and the file has no writer id, so a random split puts the same handwriting in train and test. As a rough proxy (the file order seems to follow collection order, which is not confirmed), cross-validating on contiguous blocks scores 0.972 against 0.990 for shuffled folds. Read 0.99 as optimistic for a brand-new writer.
- **Small test set.** With 360 test images and 4 errors, the third decimal is not meaningful and per-digit numbers are very uncertain.
- **Shifted digits.** Moving a test image by one pixel drops the SVM to about 0.52 to 0.54 macro F1, and the baseline to between 0.25 and 0.48. This is a diagnostic only; no decision was made from it.

## Extra experiment: shift augmentation

We added copies of each training image shifted by one pixel (four directions). Augmentation was done **inside each cross-validation fold, on the training part only**, so no shifted copy of a validation image could leak into training. The test set was not re-scored and the headline result did not change.

| Cross-validation macro F1 | Clean images | Shifted 1 px | Shifted 2 px (never trained on) |
|---|---|---|---|
| Original SVM | 0.991 | 0.55 | 0.08 |
| With augmentation | 0.992 | 0.99 | 0.49 |

Augmentation fixes the variation it is shown (1 px) and leaves clean accuracy unchanged, but it only partly covers a variation it was not shown (2 px). The headline model stays the one chosen before the test set was opened; adopting the augmented model properly would need a fresh decision from cross-validation and a new held-out check.

## Honest rules we followed

- Every decision (features, model, hyperparameters, scaling, augmentation) was made from cross-validation on the training set.
- The test set was scored once for the headline result and is not used to choose anything. The stress test reused it as a diagnostic, and the notebook says so.
- Every number comes with a range, and the main result always appears next to its baseline.

## If someone used this model tomorrow

It will always answer with one of ten digits, so a letter, a smudge or a blank image would still get a confident digit. It is only validated on small, centred, 8 x 8 digits from writers like those in the data, it is fragile to off-centre input unless augmented, and some digits are ambiguous at this resolution. A real system should pass low-confidence cases to a person.
