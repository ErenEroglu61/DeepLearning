# PREPROCESSING

1. Download: Kaggle API for Msoud, SARTAJ, Br35H, Navoneel; `fetch_figshare.py` for the figshare release (sizes checked against the figshare API).
2. `mri_audit_v2.py <src_root> <out_dir>`: enumerate images, read grayscale (figshare `.mat`: `cjdata.image` int16 min-max scaled, `cjdata.label` 1 meningioma / 2 glioma / 3 pituitary, `cjdata.PID`), hash, find exact and pHash pairs, build tier groups, propagate figshare patients, compute overlap, provenance, image- and patient-level leakage, calibration, and the patient-aware split.
3. `write_mri_docs_v2.py` writes the documentation from the audit outputs.

No image is modified or included.
