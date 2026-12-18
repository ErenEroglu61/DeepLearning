# CHANGELOG

## v2 (2026-11-24)
- Added Br35H, Navoneel and the original figshare release (five datasets, 17,895 images).
- New: dataset overlap matrix, Msoud provenance, patient-level leakage via figshare patient IDs, near-duplicate calibration, patient-aware recommended split, `clean_test_patient_level`.
- v1 columns kept; `recommended_split` is now patient-aware (it changes for some Msoud and SARTAJ images). `build_log.json` is replaced by `audit_log.json`; v1 metric names in `leakage_summary.csv` are kept as aliases.

## v1 (2026-11-23)
- Msoud and SARTAJ (10,464 images): duplicates, train/test leakage, cross-dataset overlap, label conflicts, group-aware split.
