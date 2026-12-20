# Defence outline: Sports Image Classification (level B)

About 5–7 minutes. Each heading is one slide. The demo uses notebook section 12.

## 1. Task
- Input: one photo. Output: one of 7 sports (Badminton, Cricket, Karate, Soccer, Swimming, Tennis, Wrestling).
- Use case: automatic tagging of sports photos for a news site or photo archive.
- Data: Kaggle *Sports Image Classification*, CC0, 8,227 labelled images. Kaggle's `test.csv` has no labels, so I made my own test set.

## 2. Data problems
- Class imbalance: Cricket 1,556 vs Karate 578 images.
- **59% of images had a near-copy** (resized or re-coloured), but only 2 were byte-identical.
- Found with a 64-bit difference hash. Kept one image per group, leaving 5,743 images.
- Without this, copies of the same photo would sit in both train and test: **data leakage**.

## 3. Split and metric
- 20% test (1,109 images), touched once at the end.
- 80% development set, 3 folds. Stratified (same class shares) and grouped (similar images never split).
- Scaler fitted inside each training fold; the CNN uses fixed ImageNet normalisation.
- Metric: **macro-F1**, so small classes count equally. Accuracy as a second metric.

## 4. Models and validation results
| Model | Mean macro-F1 (3 folds) | Std |
|---|---|---|
| Baseline (most frequent class) | 0.041 | 0.001 |
| Logistic regression on 32×32 pixels | 0.461 | 0.020 |
| ResNet-18 (pretrained), no augmentation | 0.932 | 0.014 |
| ResNet-18 (pretrained), with augmentation | 0.934 | 0.009 |

- Linear model: colours at fixed positions. CNN: shapes and objects anywhere in the image.
- Augmentation: +0.002 only, but more stable across folds. Honest conclusion: no clear accuracy gain.

## 5. Final result on the test set
- Selected by validation: ResNet-18 with augmentation, retrained on all 4,634 development images.
- **Test macro-F1 0.954** (95% CI 0.940–0.966), accuracy 0.955. Baseline: 0.044.
- Weakest class: Karate (F1 0.915). Most common confusion: Tennis → Badminton.

## 6. Error analysis
- Low-resolution (upscaled) images: **6.5% errors** (n = 399) vs 3.4% for high resolution (n = 710).
- Racket sports 5.6%, combat 4.6%, team 4.1%, swimming 1.2% (n = 374 / 284 / 368 / 83).

## 7. Limitation: failure case
- Show "Most confident mistakes" (section 11): a cricket ground called *Soccer* at 100%, fans called *Tennis*, a karate silhouette at sunset called *Cricket*.
- The model learns the **scene** (grass, stadium, jerseys), not the action, and is over-confident when wrong.
- Dataset bias: Wrestling = WWE shows; internet images, posters and cartoons.

## 8. Demo and reproducibility
- Open the submitted commit, then the notebook, then section 12: load `sports_resnet18.pt` and predict 8 test photos.
- Reproduce: Kaggle, GPU T4 + Internet on, Run All, about 10 minutes, `SEED = 42`, versions in `requirements.txt`.

## Likely questions (short answers)
- **Why macro-F1?** Accuracy can look good while ignoring Karate and Swimming; macro-F1 weights every class equally.
- **Why not a random split?** 59% of images had near-copies; a random split would put copies in train and test and inflate the score.
- **Why is test higher than validation?** The final model trained on 50% more data; the test set was not used for any choice.
- **What is transfer learning?** Start from a network trained on ImageNet, replace the last layer with 7 outputs, and fine-tune it on our data.
- **What would you try next?** Train with higher-resolution images, add an "other sport" class, calibrate the confidence, and test on photos from another source.
