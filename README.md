# Image-level fracture classification on musculoskeletal radiographs (FracAtlas)

## 1. Background and motivation
Fractures are one of the most common reasons for a radiograph, and subtle ones are among the findings most often missed, especially when no musculoskeletal specialist is reading. Automated triage could flag studies for priority review. FracAtlas is one of the few openly licensed, radiologist-annotated fracture datasets, but like many public medical image sets it has quirks that can quietly inflate reported performance. This project trains a realistic CPU-feasible model **and** documents those pitfalls.

## 2. Research question
> How well can an ImageNet-pretrained CNN, fine-tuned on FracAtlas, separate fractured from non-fractured radiographs **once duplicate leakage is removed**, and how much of that performance could come from non-pathological cues (metadata, implants, acquisition batch)?

## 3. Dataset

| Item       | Detail                                                                                                                                                                                                                                                                                                                               |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Kaggle     | <https://www.kaggle.com/datasets/mahmudulhasantasin/fracatlas-original-dataset> (342.74 MB, "Version 1")                                                                                                                                                                                                                             |
| Original   | Abedeen I. et al. *FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs.* Sci Data 10, 521 (2023), doi:[10.1038/s41597-023-02432-4](https://doi.org/10.1038/s41597-023-02432-4). Figshare doi:[10.6084/m9.figshare.22363012](https://doi.org/10.6084/m9.figshare.22363012) |
| Licence    | **CC BY 4.0** (original). The Kaggle page lists CC0, but the original attribution licence governs, so cite the paper.                                                                                                                                                                                                                |
| Provenance | 3 hospitals/diagnostic centres in Bangladesh, 2021–2022. Selected from 14,068 scans (chest, skull and spine removed). Labels from 2 radiologists, with disagreements resolved by an orthopaedic surgeon.                                                                                                                             |
| Content    | 4,083 JPEG radiographs: 717 fractured (17.6%) and 3,366 non-fractured. Regions: hand 1,538, leg 2,273, hip 338, shoulder 349 (images can show several).                                                                                                                                                                              |
| Structure  | `FracAtlas/images/{Fractured,Non_fractured}/IMG*.jpg`; `dataset.csv` (image_id plus 12 binary/count columns: region, `mixed`, `hardware`, `multiscan`, `fractured`, `fracture_count`, view); `Annotations/` in COCO, VGG, YOLO and Pascal VOC format (922 fracture boxes/masks); `Utilities/Fracture Split/` (fractured images only) |
| Missing    | No patient IDs, age, sex or hospital per image. This matters for leakage control (see below).                                                                                                                                                                                                                                        |

### Data-quality audit (`results/data_audit.json`, `eda_*.png`)

| Check                                                                                          | Finding                                                                                                                                                                                                                                                                                                                        |
| ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Metadata / annotation consistency                                                              | 0 missing values. `fracture_count` equals the number of YOLO boxes for every image.                                                                                                                                                                                                                                            |
| File integrity                                                                                 | All 4,083 files open, but **59 JPEGs are truncated** (all non-fractured). They decode with a grey band at the bottom.                                                                                                                                                                                                          |
| Image size                                                                                     | Mostly 373×454 / 454×373. **351 high-resolution originals** (≈2304×2880) have a fracture rate of **29%** against 16.5% for the rest.                                                                                                                                                                                           |
| **Duplicates** (256-bit perceptual hash, Hamming ≤ 24; a sample of pairs was checked visually) | **140 near-identical pairs**, forming 111 duplicate groups that cover 235 images. 16 pairs are the *same radiograph stored at two resolutions*.                                                                                                                                                                                |
| **Contradictory labels**                                                                       | **5 duplicate groups (11 images) carry both labels** for the same picture.                                                                                                                                                                                                                                                     |
| Leakage risk                                                                                   | A naive random 85/15 image split would put **29 of 613 test images** into the test set with a duplicate already in training.                                                                                                                                                                                                   |
| Shortcut cues                                                                                  | Orthopaedic **hardware** is present in 99 images, and 98% of them are labelled fractured (post-operative films). Fracture prevalence varies sharply with image-ID block (83% for IDs 2250–2500 and 56% for 2500–2750, against 2–9% below ID 2250 and 12–23% above ID 2750), and so does resolution: a strong **batch effect**. |

## 4. ML problem definition
* **Type:** binary image classification (image level). Localisation and segmentation were not attempted: on CPU only, a detector could not be trained to a defensible standard, and the classification framing matches the dataset's primary label.
* **Input:** one grey-scale radiograph, letter-boxed (aspect ratio kept) to 256×256.
* **Target:** `fractured` ∈ {0, 1}.

## 5. Methodology

```
4,083 images ─ audit ─ drop 11 label-conflicting duplicates ─ keep 1 copy per duplicate group ─> 3,954 images (688 fractured)
   └─ groups = union(similar-image clusters [pHash ≤ 40], blocks of 10 consecutive image IDs)  → 396 groups
        └─ StratifiedGroupKFold → train 2,820 (493 fx) | val 571 (97 fx) | test 563 (98 fx); no group crosses splits
```
* **Why the groups:** with no patient IDs, two proxies keep likely-related images together. (1) Visually similar images, which may be the same patient or study. (2) Runs of consecutive IDs, since images exported together are likely from the same visit. In an exploratory check, neighbouring IDs shared a label 90% of the time (71% for random pairs) and a body region 69% of the time (45% for random pairs). This is a **heuristic**, not true patient-level separation.
* **Preprocessing:** RGB→grey, letter-box to 256 px (so the large originals are not stretched), scale to [0, 1], ImageNet normalisation after repeating the grey channel to 3 channels.
* **Augmentation (train only):** horizontal flip, ±10° rotation, ±5% translation, 0.9–1.1 scale, brightness and contrast ±20%.
* **Training:** ResNet-18 (ImageNet weights), all layers fine-tuned, AdamW (lr 1e-4, wd 1e-4), cosine schedule, batch 32, BCE with `pos_weight` = 4.7 (class imbalance), up to 15 epochs, early stopping (patience 4) on **validation** ROC-AUC. The best checkpoint (epoch 8 of 12) is kept.
* **Thresholds** are chosen on **validation only**: (a) Youden's J; (b) the highest threshold reaching ≥ 90% validation sensitivity (a triage-style operating point). The test set is evaluated once.

## 6. Algorithms and why

| Model                                                                           | Purpose                                                                                                                                                                   |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Constant prevalence score                                                       | Floor (AUC 0.5, PR-AUC = prevalence)                                                                                                                                      |
| Metadata logistic regression (region, view, multiscan, resolution) ± `hardware` | **Shortcut check:** how much is predictable *without looking at bone*                                                                                                     |
| Linear probe on frozen ImageNet ResNet-18 features                              | Measures how far generic features get before any fine-tuning                                                                                                              |
| **Fine-tuned ResNet-18**                                                        | Main model. A small, well-understood architecture that trains in about 4 min/epoch on 2 CPU cores and is less prone to overfitting about 2.8k images than larger networks |

## 7. Evaluation metrics
ROC-AUC (threshold-free ranking) and **PR-AUC** (more informative at 17% prevalence). At the fixed thresholds: sensitivity, specificity, PPV, NPV, F1 and balanced accuracy. Plus the confusion matrix, Brier score and calibration curve. **95% CIs** come from 2,000 **group-level bootstrap** resamples, so correlated images are resampled together. A **subgroup analysis** covers region, hardware, original resolution and multi-view images. **Grad-CAM pointing game:** the share of fractured test images whose CAM peak falls within 15 px of a radiologist box, compared with the hit rate of a uniformly random point.

## 8. Results (actual run, seed 42, CPU; `results/metrics.json`)

**Test set (n = 563, 98 fractured):**

| Model                           | ROC-AUC   | PR-AUC    | Sens. | Spec. | F1    |
| ------------------------------- | --------- | --------- | ----- | ----- | ----- |
| Prevalence                      | 0.500     | 0.174     | –     | –     | –     |
| Metadata LR (no hardware)       | 0.662     | 0.253     | 0.694 | 0.561 | 0.368 |
| Metadata LR (+ hardware)        | 0.737     | 0.406     | 0.724 | 0.662 | 0.436 |
| Linear probe (frozen ResNet-18) | 0.800     | 0.546     | 0.704 | 0.705 | 0.454 |
| **Fine-tuned ResNet-18**        | **0.854** | **0.636** | 0.612 | 0.886 | 0.569 |

**Fine-tuned ResNet-18 at the two validation-chosen operating points** (group-bootstrap 95% CI):

|                            | Youden threshold (0.58) | High-sensitivity threshold (0.19) |
| -------------------------- | ----------------------- | --------------------------------- |
| ROC-AUC                    | 0.854 [0.796 – 0.903]   | same                              |
| PR-AUC                     | 0.636 [0.463 – 0.770]   | same                              |
| Sensitivity                | 0.612 [0.480 – 0.723]   | 0.878 [0.807 – 0.941]             |
| Specificity                | 0.886 [0.837 – 0.928]   | 0.684 [0.618 – 0.740]             |
| PPV / NPV                  | 0.531 / 0.916           | 0.369 / 0.964                     |
| Confusion (TP, FP, TN, FN) | 60, 53, 412, 38         | 86, 147, 318, 12                  |

Validation ROC-AUC was 0.907 and the Brier score 0.126. Runtime was 50 min on 2 CPU cores.

**Subgroups (test, Youden threshold):**

| Subgroup          | n (fx)   | AUC   | Sens. | Spec. |
| ----------------- | -------- | ----- | ----- | ----- |
| Leg               | 296 (27) | 0.928 | 0.741 | 0.941 |
| Hand              | 232 (68) | 0.769 | 0.588 | 0.780 |
| Shoulder          | 50 (13)  | 0.782 | 0.769 | 0.757 |
| Hip               | 35 (5)   | 0.733 | 0.000 | 0.900 |
| No hardware       | 545 (82) | 0.846 | 0.598 | 0.890 |
| Hardware present  | 18 (16)  | 0.594 | 0.688 | 0.000 |
| High-res original | 99 (5)   | 0.740 | 0.400 | 0.777 |
| Low-res original  | 464 (93) | 0.874 | 0.624 | 0.914 |

**Explainability:** the Grad-CAM peak fell on or near a radiologist box in **21.4%** of fractured test images, against **5.5%** expected by chance. Attention is better than random but often diffuse, or centred on implants or soft tissue (`gradcam_examples.png`).
**Post-hoc truncation check** (`posthoc_truncation_check.py`): the 6 truncated (all non-fractured) test images received *higher*, not lower, fracture probabilities (mean 0.35 vs 0.19). There is no sign the grey-band artefact was used as a "non-fractured" cue, though n is tiny.

## 9. Interpretation
* The fine-tuned CNN clearly beats every baseline (AUC 0.854 vs 0.800 for the linear probe and 0.66–0.74 for metadata alone). It learns image content beyond region, view and acquisition.
* **But metadata alone reaches AUC 0.66–0.74**, so part of any FracAtlas score reflects case mix and acquisition rather than fracture morphology. Reported accuracies of 95–100% on this dataset should be read with that in mind, along with the duplicates found here.
* **Performance is uneven:** best on legs, weaker on hands (small bones, the most fractures) and hips (only 5 test fractures, none detected at the Youden threshold).
* **Hardware:** almost all images with implants are labelled fractured. The model does not reach 100% on them (sensitivity 0.69), so it has not simply learned "metal = fracture", but n = 18 is too small to be sure, and the CAMs sometimes highlight implants.
* **Operating point matters.** At ~90% sensitivity, roughly 1 in 3 positive calls is correct (PPV 0.37 at 17% prevalence), which would be acceptable only for a triage or second-reader role.
* The 95% CIs are wide (sensitivity 0.48–0.72 at Youden), because only 98 fractured test images exist.

## 10. Limitations
* **No patient IDs**, so patient-level separation is approximated, not guaranteed. Remaining same-patient leakage would make the estimates optimistic.
* A single geographic source (3 Bangladeshi centres), mostly low-resolution re-exported JPEGs, and adult-and-paediatric mixing with no age labels. Generalisation to other scanners, populations or DICOM pipelines is **unknown**.
* 11 images with contradictory duplicate labels show that label noise exists elsewhere too. The reference standard is radiologist reading, not CT or follow-up.
* One random seed and one split. Hyperparameters were not tuned extensively (a CPU budget). Image-level only, with no localisation output.
* **Not a medical device and not clinically validated.** Suitable for education and methodological research only.

## 11. Future work
Train on GPU at higher resolution (fractures are small), with several seeds and cross-validated splits. Use detection or segmentation models (e.g., YOLO) with mAP/IoU on the supplied boxes. Run external validation (e.g., MURA, GRAZPEDWRI-DX). Train hardware-stratified or with hardware excluded. Calibrate (temperature scaling). Measure radiologist-in-the-loop impact.

## 12. Reproduce
**Notebook:** `jupyter notebook project2.ipynb`. Set `DATA_DIR` in the Configuration cell, then use *Kernel → Restart & Run All* (≈50 min). The notebook runs the same code as the script. It was executed here in `QUICK` mode, where its metrics matched the script's quick-mode run exactly. The full 50-minute run reported above was done with the script.

**Script:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python project2.py --data-dir /path/to/FracAtlas        # ≈50 min on 2 CPU cores; much faster on GPU
python posthoc_truncation_check.py --data-dir /path/to/FracAtlas
python project2.py --data-dir /path/to/FracAtlas --quick   # 600-image smoke test (~4 min)
```
On Kaggle, attach the dataset and enable Internet (for the ResNet-18 weights). The script finds `/kaggle/input/**/FracAtlas/dataset.csv` and writes to `/kaggle/working/results`. The preprocessed image cache goes to `cache/` and can be deleted.

**What was tested:** the full pipeline ran end-to-end on CPU (PyTorch 2.15 CPU, torchvision 0.29), and all numbers above come from that run. The data was a byte-identical mirror of this Kaggle dataset (same archive size and layout) because Kaggle downloads are blocked in the build environment. The GPU code path and the Kaggle notebook environment were **not** tested. On GPU, results may differ slightly because of non-deterministic kernels.
