"""Helpers for the brain tumour MRI audit (v2).

    import apply_clean_split as acs
    meta = acs.load_meta("/kaggle/input/brain-tumor-mri-duplicate-and-leakage-audit/image_metadata.csv")
    paths = acs.attach_paths(meta, msoud_dir="/kaggle/input/brain-tumor-mri-dataset", sartaj_dir="/kaggle/input/brain-tumor-classification-mri")
    test = acs.clean_test(paths, "msoud", patient_level=True)
"""
import os
import pandas as pd

def load_meta(csv_path):
    return pd.read_csv(csv_path)

def attach_paths(meta, **roots):
    """roots: msoud_dir=..., sartaj_dir=..., br35h_dir=..., navoneel_dir=..., figshare_dir=..."""
    m = {k.replace("_dir", ""): v for k, v in roots.items()}
    def to_path(image_id):
        ds, rest = image_id.split("/", 1)
        root = m.get(ds)
        return os.path.join(root, *rest.split("/")) if root else None
    out = meta.copy(); out["path"] = out["image_id"].map(to_path); return out

def clean_test(meta, dataset, patient_level=True):
    col = "clean_test_patient_level" if patient_level else "clean_test_original"
    return meta[(meta.dataset == dataset) & (meta.split == "testing") & meta[col]]

def external_for_msoud(meta, dataset):
    """Images of another dataset whose duplicate group never occurs in Msoud Training."""
    ms_tr = set(meta[(meta.dataset == "msoud") & (meta.split == "training")].group_phash4)
    return meta[(meta.dataset == dataset) & ~meta.group_phash4.isin(ms_tr)]

def split_lists(meta, dataset):
    sub = meta[meta.dataset == dataset]
    return {s: sub[sub.recommended_split == s] for s in ["train", "validation", "test"]}
