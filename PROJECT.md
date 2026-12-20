# Project report

## Submission details

* Project title: Sports Image Classification: recognising 7 sports in photos with a fine-tuned CNN
* Target level (A, B, or D): B
* Kaggle competition or dataset URL: https://www.kaggle.com/datasets/sidharkal/sports-image-classification
* Repository URL: https://github.com/nayal1/itb-3004-kaggle-final-project

## Prediction task and data

**Question.** Given one photo, which of 7 sports does it show: Badminton, Cricket, Karate, Soccer, Swimming, Tennis or Wrestling? This is single-label multi-class image classification.

**Intended use.** Automatic tagging of sports photos for a news site, photo archive or social-media feed, so editors can search and group pictures by sport. A wrong tag is an inconvenience, not a safety risk, and a human can correct it.

**Target and unit of observation.** One row is one image file. The target is the `label` column of `train.csv` (7 classes).

**Source and terms.** Kaggle dataset *Sports Image Classification* by Siddheshwar Harkal, licence **CC0 1.0 (public domain)**. The images were collected from the internet. Although CC0 allows redistribution, the images are **not** committed to this repository; the `.gitignore` excludes `/data/`.

**How to get the data.**
1. Open the dataset page above (a free Kaggle account is needed).
2. Easiest: open the notebook on Kaggle with *Copy & Edit*, or create a notebook from the dataset page. The data appears under `/kaggle/input/`.
3. To run elsewhere, click *Download*, unzip, and place the folder so that `.../dataset/train.csv` and `.../dataset/train/` exist under `/kaggle/input/` (the notebook finds `train.csv` with a recursive search).

`test.csv` (2,056 images) has **no labels**, so it cannot be used for evaluation; our test set is carved out of the 8,227 labelled images.

## Data preparation and split

**Data issues found** (notebook sections 1–5):

| Issue | Finding | Handling |
|---|---|---|
| Class imbalance | Cricket 1,556 images vs Karate 578 (2.7×); always predicting Cricket gives 18.9% accuracy | Macro-F1 as main metric; stratified splits |
| Near-duplicates | 4,892 of 8,227 images (59%) have at least one near-copy (2,409 groups, up to 5 images each); only 2 are byte-identical, so an md5 check alone would miss them | Kept one image (the largest) per group of similar images |
| Bad images | 1 image of 1×1 px (also counted as blank) | Removed images under 32 px or nearly one colour |
| Mixed resolution | Original sizes from tiny to ~4,800 px; median about 300×205 px | All images resized to 224×224; error analysis by resolution |
| Label/content quirks | *Wrestling* is mostly WWE shows; *Soccer* includes cartoons; many close-ups and posed team photos | Discussed as a limitation |

Missing values: none in the table, no unreadable files.

**Near-duplicate detection.** Each image gets a 64-bit difference hash (grayscale 9×8 thumbnail, compare neighbouring pixels). Images with at most 4 differing bits are linked into groups (connected components); one image per group is kept.

**Split strategy and sizes.** After cleaning **5,743** images remain.
* **Test set: 1,109 images (20%)**, held out with `StratifiedGroupKFold` and used once, at the end.
* **Development set: 4,634 images**, split into **3 stratified, grouped folds** (about 3,090 train / 1,545 validation images per fold). Every model is compared on the same folds.

**Leakage guards.**
1. Duplicates are removed *before* splitting, and a looser threshold (≤ 8 differing bits) defines `split_group`; a group is never split across train/validation/test. `assert` statements in section 6 check this.
2. Preprocessing is fitted inside the training fold only: `StandardScaler` sits in a scikit-learn `Pipeline`; the CNN uses the fixed ImageNet mean/std (nothing is estimated from our data).
3. Model choices (augmentation on/off) are made on validation folds only; the test set is touched once.
4. The baseline is fitted on the training data only.

## Metric, baseline, and experiments

**Metric.** Macro-F1 (higher is better, range 0–1): F1 is computed per class and averaged with equal weight, so the rare classes (Karate, Swimming) count as much as Cricket. Accuracy is reported as a secondary, easy-to-read metric. Accuracy alone would reward ignoring small classes.

**Models (all on the same 3 folds, seed 42).**

| # | Model | Family | Input |
|---|---|---|---|
| 1 | Baseline: most frequent class | — | — |
| 2 | Logistic regression (`C=0.001`, standardised) | Linear model | raw pixels of 32×32 images (3,072 features) |
| 3 | ResNet-18 pretrained on ImageNet, fine-tuned, **no augmentation** | Convolutional neural network | 224×224 RGB |
| 4 | Same ResNet-18, **with augmentation** | Convolutional neural network | 224×224 RGB |

CNN training: AdamW, learning rate 3e-4 with one-cycle schedule, 8 epochs, batch 64, mixed precision on a Kaggle T4 GPU.

**Consequential modelling choice compared:** data augmentation (random zoom 75–100%, shift, horizontal flip, small brightness/contrast changes) versus none, with everything else fixed.

**Validation results (macro-F1 per fold).**

| Model | Fold 1 | Fold 2 | Fold 3 | Mean macro-F1 | Std | Mean accuracy |
|---|---|---|---|---|---|---|
| Baseline (most frequent) | 0.042 | 0.041 | 0.041 | 0.041 | 0.001 | 0.169 |
| Logistic regression (pixels) | 0.480 | 0.439 | 0.464 | 0.461 | 0.020 | 0.465 |
| CNN ResNet-18, no augmentation | 0.930 | 0.920 | 0.948 | 0.932 | 0.014 | 0.931 |
| CNN ResNet-18, with augmentation | 0.930 | 0.926 | 0.944 | **0.934** | **0.009** | 0.932 |

**How results varied.** Fold-to-fold differences are small compared with the gaps between model families: the logistic regression ranges 0.439–0.480 (±0.02), the CNNs 0.920–0.948. Fold 3 is the easiest fold for both CNN settings and fold 2 the hardest, so part of the variation comes from which images land in each fold, not from the model.

**Effect of augmentation.** Augmentation raised mean macro-F1 by only 0.002 (0.932 → 0.934) and reduced the spread across folds (std 0.014 → 0.009; worst fold 0.920 → 0.926). The mean difference is smaller than the fold-to-fold variation, so the honest conclusion is: augmentation made the model slightly more *stable*, but there is no clear evidence that it made it more *accurate* on this data. The training loss shows why it matters little here: without augmentation the network memorises the training set (loss 0.003–0.006 by epoch 8), but the pretrained features still generalise well.

**Linear model vs CNN.** Logistic regression on raw pixels reaches 0.46, far above the baseline (0.04) but far below the CNN (0.93). A linear model can only use colours at fixed positions (e.g. "a lot of blue" → Swimming); it cannot recognise a racket or a ball wherever it appears. The pretrained CNN can.

**Selection.** The rule fixed in advance was: choose the CNN setting with the highest mean validation macro-F1. This selected **ResNet-18 with augmentation** (0.934 vs 0.932). Because the gap is tiny, the lower variance across folds is the more convincing reason for this choice; either setting would have been a reasonable final model.

Supporting plot: notebook section 9 (macro-F1 per fold for every model).

## Final result and limitations

**Held-out test result.** The selected model was retrained on all 4,634 development images and evaluated once on 1,109 test images.

| Model | Test macro-F1 | Test accuracy |
|---|---|---|
| Baseline (most frequent) | 0.044 | 0.182 |
| **CNN ResNet-18 with augmentation** | **0.954** | **0.955** |

95% bootstrap interval for test macro-F1 (1,000 resamples): **0.940–0.966**.

The test score is a little higher than the validation mean (0.934). This is expected: the final model was trained on all 4,634 development images instead of about 3,090 per fold (50% more data). The test set was not used for any decision.

Per-class test F1: Swimming 0.988, Cricket 0.980, Wrestling 0.966, Badminton 0.945, Soccer 0.945, Tennis 0.936, **Karate 0.915** (lowest; precision 0.886, so other sports are sometimes called Karate).

Confusion matrix and per-class report: notebook section 10.

**Error comparison across groups (test set).**

*By original image resolution* (shorter side; images under 224 px were upscaled):

| Group | n | Errors | Error rate | Accuracy ± 95% CI |
|---|---|---|---|---|
| High resolution (≥ 224 px) | 710 | 24 | 3.4% | 0.966 ± 0.013 |
| Low resolution (< 224 px, upscaled) | 399 | 26 | 6.5% | 0.935 ± 0.024 |

*By sport family:*

| Group | Classes | n | Errors | Error rate | Accuracy ± 95% CI |
|---|---|---|---|---|---|
| Racket | Badminton, Tennis | 374 | 21 | 5.6% | 0.944 ± 0.023 |
| Combat | Karate, Wrestling | 284 | 13 | 4.6% | 0.954 ± 0.024 |
| Team | Cricket, Soccer | 368 | 15 | 4.1% | 0.959 ± 0.020 |
| Water | Swimming | 83 | 1 | 1.2% | 0.988 ± 0.023 |

**What the comparison shows.**
* **Resolution matters most.** Low-resolution images have about **twice the error rate** (6.5% vs 3.4%). They make up 36% of the test set but more than half of the errors (26 of 50). Upscaled images are blurry, so small cues such as a shuttlecock or a ball are lost. The confidence intervals overlap slightly, so this is strong but not conclusive evidence with n = 399 and 710.
* **Sport families differ less.** Racket sports have the highest error rate (5.6%); the single most common confusion is Tennis → Badminton (7 images), which share rackets, nets and court lines. Swimming is almost always right (1 error in 83) because water is a very distinctive background. The differences between Racket, Combat and Team are within the confidence intervals, so they should not be over-interpreted.
* Most common confusions (true → predicted): Tennis → Badminton 7, Soccer → Tennis 5, Tennis → Karate 5, Soccer → Cricket 4, Wrestling → Badminton 4.

**Failure case / limitations.**

1. **Failure case: the model recognises the scene, not the action.** The most confident mistakes (notebook section 11) are photos where the sport's equipment is not visible: a cricket ground predicted as *Soccer* with 100% confidence (green grass, stadium), a crowd of football fans predicted as *Tennis* (100%), players celebrating in jerseys, two people posing in sports shirts, a karate kick in silhouette at sunset predicted as *Cricket* (96%). The CNN leans on context such as grass, stands and clothing. It is also **over-confident** when wrong (≥ 92% on all 12 shown mistakes), so its confidence should not be trusted as a probability without calibration.
2. **Dataset bias.** Images were scraped from the internet. *Wrestling* is mostly WWE entertainment shows, *Soccer* includes cartoons, and many images are posters or posed group photos. The model may do worse on Olympic wrestling, amateur matches or broadcast video frames.
3. **Only 7 classes.** Any photo of another sport (basketball, boxing…) is forced into one of the 7 classes; there is no "other" option.
4. **Near-duplicate detection is approximate.** The 64-bit hash misses heavily cropped or mirrored copies. One `split_group` contains 48 images, a sign that a few unrelated but similar-looking images (e.g. dark arena photos) were chained together; this only makes the split more conservative.
5. **Small-sample uncertainty.** Karate (74) and Swimming (83) have few test images, so their per-class scores can move by several points with a handful of images.

Kaggle result link: N/A. This is a dataset, not a competition, and its `test.csv` has no public labels or leaderboard.

## Reproduction steps

1. Open the notebook sports-image-classification-itb-3004.ipynb on Kaggle (or import it with *File → Import Notebook* into a notebook created from the dataset page).
2. Settings: **Accelerator → GPU T4** (T4 x2 also works; one GPU is used) and **Turn on internet** (downloads the ResNet-18 ImageNet weights from PyTorch). GPU and internet require a phone-verified Kaggle account.
3. *Run All* (or *Save Version → Save & Run All*). Run time: about 10 minutes (9 min 43 s for Version 1) on a T4.
4. Outputs are written to `/kaggle/working/`: `cv_scores.csv`, `cv_summary.csv`, `test_results.csv`, `test_predictions.csv`, the figures, and the model `sports_resnet18.pt` (not committed: 45 MB).
5. Seeds: `SEED = 42` for Python, NumPy, PyTorch and all splits; `cudnn.deterministic = True`. GPU results can still differ in the third decimal between runs.
6. Package versions: see `requirements.txt` (printed in section 0 of the notebook).

Local run (optional): `pip install -r requirements.txt`, place the data under `/kaggle/input/` as described above, run the notebook with Jupyter.

## Sources and assistance

* Dataset: Siddheshwar Harkal, *Sports Image Classification*, Kaggle, CC0 1.0.
* Pretrained model: ResNet-18 ImageNet weights from torchvision. He, K., Zhang, X., Ren, S. and Sun, J. (2016), *Deep Residual Learning for Image Recognition*, CVPR.
* Libraries: PyTorch, torchvision, scikit-learn, NumPy, pandas, SciPy, Pillow, Matplotlib.
* Difference hash for near-duplicates: standard "dHash" technique (gradient of a 9×8 grayscale thumbnail).
* **

## Defence materials

[](defence/DEFENCE.md)DEFENCE.md: outline covering the task, split, baseline, results, and limitations.


