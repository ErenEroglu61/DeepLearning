# Brain Tumor MRI: Duplicate & Leakage Audit (v2: five datasets, patient-level)

The most used brain tumour MRI datasets on Kaggle are largely the same images. This audit hashes every one of **17,895 images from five datasets** (Msoud, SARTAJ, Br35H, Navoneel and the original figshare release by Cheng et al.) and reports, image by image, where each one also appears, which test images are copies of training images, where the most popular dataset actually came from, and, new in v2, **which test images share a patient with the training set**, using the patient IDs that only the original figshare release carries.

**No images are redistributed.** Every row points to a file path inside the original datasets so you can join it back.

## What v2 adds

- Three more datasets: Br35H, Navoneel and the original figshare release (3,064 T1-weighted contrast-enhanced slices from 233 patients, CC BY 4.0).
- **Provenance of Msoud:** how much of the most downloaded brain MRI dataset on Kaggle is SARTAJ, figshare or Br35H.
- **Patient-level leakage:** figshare patient IDs propagated to every matching copy, exposing test images whose patient is in the training set even when the image itself is different.
- **A threshold calibration:** figshare slices are known to be distinct, so near-duplicate links within figshare measure how often the near-duplicate tier joins different slices of the same patient (and how often it joins different patients).
- A **patient-aware recommended split** and a stricter `clean_test_patient_level` flag.

v1 columns and files are kept, so existing code keeps working.

## The five datasets

| Dataset | Images | Distinct (exact) | Distinct (pHash <= 4) |
|---|---|---|---|
| Msoud (masoudnickparvar/brain-tumor-mri-dataset) | 7,200 | 6,878 | 4,731 |
| SARTAJ (sartajbhuvaji/brain-tumor-classification-mri) | 3,264 | 2,870 | 2,333 |
| Br35H (ahmedhamada0/brain-tumor-detection) | 3,861 | 3,042 | 1,095 |
| Navoneel (navoneel/brain-mri-images-for-brain-tumor-detection) | 506 | 228 | 204 |
| figshare (Cheng et al., DOI 10.6084/m9.figshare.1512427) | 3,064 | 3,064 | 2,418 |

Copies inside the datasets themselves: all 801 Br35H images in the Mask R-CNN `TRAIN/VAL/TEST` folders are exact copies of images in its `yes/` folder (and some of the 60 `pred/` images copy `yes/` or `no/`), and Navoneel ships its 253 images twice (top-level `yes/no` and `brain_tumor_dataset/yes/no`). Both are counted as published. Beyond exact copies, Br35H has many near-duplicates within `yes/` and `no/` (3,861 files, 1,095 distinct at pHash <= 4).

## Overlap between datasets (pHash <= 4)

Share (%) of the row dataset's images that also appear in the column dataset; the diagonal is duplication within the dataset. Membership is by duplicate group (connected components), so a link can run through a third dataset; that is why these shares differ slightly from pairwise flags such as `in_both_datasets`.

| found in -> | msoud | sartaj | br35h | navoneel | figshare |
|---|---|---|---|---|---|
| **msoud** | 49.7 | 41.2 | 24.6 | 7.5 | 25.7 |
| **sartaj** | 84.7 | 45.7 | 13.7 | 3.4 | 72.0 |
| **br35h** | 44.0 | 15.9 | 92.4 | 23.6 | 0.1 |
| **navoneel** | 49.0 | 39.5 | 99.2 | 100.0 | 0.0 |
| **figshare** | 62.0 | 78.3 | 0.8 | 0.0 | 33.5 |

Read it as: 78% of the original figshare slices are in SARTAJ, 62% are in Msoud, and 99% of Navoneel is inside Br35H.

## Where Msoud comes from

| First match among the other datasets | Msoud images | Share |
|---|---|---|
| not found in the four other datasets | 3,169 | 44.0% |
| figshare | 1,849 | 25.7% |
| sartaj | 1,116 | 15.5% |
| br35h | 1,066 | 14.8% |

Priority order: figshare, then SARTAJ, then Br35H, then Navoneel. Images "not found" have no match at pHash <= 4 in the four other datasets as downloaded; they may come from sources not audited here or be versions transformed beyond the threshold (for example re-cropped). This audit does not tell those apart.

| Msoud class | br35h | figshare | not found in the four other datasets | sartaj |
|---|---|---|---|---|
| glioma | 0 | 339 | 1,384 | 77 |
| meningioma | 0 | 688 | 860 | 252 |
| notumor | 1,066 | 3 | 0 | 731 |
| pituitary | 0 | 819 | 925 | 56 |

The `notumor` class and the tumour classes come from different places: 1,066 of Msoud's 1,800 `notumor` images trace to Br35H and 731 to SARTAJ, while no tumour image traces to Br35H and 1,846 trace to figshare. A classifier can partly separate the classes by source (image size, contrast, cropping) rather than by anatomy, so high `notumor` accuracy on Msoud says little about detecting tumours on new scanners.

## Test-set leakage (image level)

| Finding | Exact | pHash <= 4 | pHash <= 6 |
|---|---|---|---|
| Msoud Testing images also in Msoud Training | 114 | 714 | 981 |
| ... % of Msoud Testing | 7.12 | 44.62 | 61.31 |
| SARTAJ Testing images also in SARTAJ Training | 251 | 262 | 271 |
| ... % of SARTAJ Testing | 63.71 | 66.5 | 68.78 |
| Distinct images across all five datasets | 11,991 | 6,352 | 4,438 |
| Duplicate pairs | 8,339 | 44,217 | 58,689 |

## Test-set leakage (patient level)

| Dataset | Testing images | Traced to a figshare patient | Patients | With that patient in Training | Of those, not image duplicates |
|---|---|---|---|---|---|
| msoud | 1,600 | 218 | 136 | 211 (96.79%) | 141 |
| sartaj | 394 | 30 | 22 | 30 (100.0%) | 3 |

Among Msoud test images that can be traced to a figshare patient, 96.79% have the same patient in the training set, and 141 of them are different slices that no image-level check would flag. Only images traced to figshare can be checked this way, so this is a lower bound for the whole dataset.

## Calibration of the near-duplicate tier

Within figshare, where every slice is distinct: 0 exact pairs, 728 pairs at pHash <= 4 (0.894 same patient) and 1228 more at pHash 5-6 (0.672 same patient). So a pHash <= 4 link means "same image or an adjacent slice of the same scan" in most cases, which is leakage either way; roughly 11% of such links join different patients and should be read as false links.

## Files

| File | What it is |
|---|---|
| `image_metadata.csv` | One row per image (17,895): dataset, split, label, figshare patient ID (figshare rows) or matched figshare patient (copies), hashes, quality metrics, duplicate groups at three tiers, `leak_train_test`, `in_both_datasets`, `sartaj_in_msoud_training`, `label_conflict`, `msoud_provenance`, `patient_in_training`, `clean_test_original`, `clean_test_patient_level`, `leakfree_group`, `recommended_split` |
| `duplicate_pairs.csv` | Every duplicate pair (58,689) with match type, tier, pHash distance, datasets, splits, labels, patient IDs, label compatibility, relation |
| `duplicate_groups.csv` | Duplicate groups (pHash <= 4) with datasets, labels and figshare patients |
| `dataset_overlap_matrix.csv` | The overlap table above |
| `msoud_provenance.csv` | Msoud images by split, label and source |
| `patient_leakage.csv` | The patient-level table above |
| `leakage_summary.csv` | All metrics at the three tiers |
| `class_distribution.csv`, `recommended_split_counts.csv` | Per dataset, split and label; counts of the recommended split |
| `mri_audit_v2.py`, `fetch_figshare.py` | Audit script (five datasets) and figshare downloader; `mri_duplicate_audit.py` is the v1 script |
| `apply_clean_split.py` | Helpers to attach file paths and select clean test sets |
| `audit_log.json` | Statistics quoted here |
| `DATA_DICTIONARY.csv`, `SOURCES.md`, `CREDITS.md`, `CITATION.md`, `LICENSE`, `DATA_QUALITY_REPORT.md`, `PREPROCESSING.md`, `CHANGELOG.md` | Documentation |

## How to use it

1. **Evaluate honestly on the original split:** report accuracy on `clean_test_patient_level == True` next to the full test set.
2. **Start clean:** use `recommended_split`, which never puts duplicates or images of the same traced patient on both sides.
3. **Cross-dataset claims:** before calling SARTAJ, Br35H or Navoneel an external test set for a Msoud model, drop images whose `group_phash4` also occurs in Msoud Training.
4. **Patient-aware cross-validation on figshare itself:** group by `patient_id`.

## Method

Every image is read in grayscale (figshare `.mat` slices are int16 and are min-max scaled to 0-255), then hashed four ways (file MD5 where a file exists, pixel MD5, 64x64-thumbnail MD5, 64-bit pHash and dHash). Exact groups come from identical hashes; near-duplicates from pHash Hamming distance over all 17,895 x 17,895 pairs. Duplicate groups are connected components per tier. Figshare patient IDs are propagated through pHash <= 4 groups, and the recommended split is built on the union of duplicate groups and patients, stratified by label, with seed 42.

## Source and licence

- Msoud: CC BY 4.0. SARTAJ: MIT. figshare (Cheng): CC BY 4.0. Br35H and Navoneel: "copyright authors" on Kaggle, analysed here only as hashes and metadata.
- This audit (tables, scripts, documentation): CC BY 4.0, Rajan Das Gupta. No image data is included.

## Research context

This audit started from our own earlier work, which trained on Msoud and tested on SARTAJ as an unseen set. v1 showed SARTAJ is largely inside Msoud; v2 adds that both draw on the same figshare release, so the overlap reaches the patient level.

If this saves you from an inflated result, an upvote helps others find it.
