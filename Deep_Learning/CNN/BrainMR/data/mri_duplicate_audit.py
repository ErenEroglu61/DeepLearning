"""Duplicate / leakage audit of two public brain-tumor MRI datasets.
Usage: python mri_audit.py <msoud_dir> <sartaj_dir> <out_dir>
Writes image_metadata.csv, duplicate_pairs.csv, duplicate_groups.csv, leakage_summary.csv, class_distribution.csv
"""
import os, sys, hashlib, json, time
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image
import imagehash
import cv2

msoud, sartaj, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
CLASS_MAP = {"glioma": "glioma", "glioma_tumor": "glioma", "meningioma": "meningioma", "meningioma_tumor": "meningioma",
             "notumor": "notumor", "no_tumor": "notumor", "pituitary": "pituitary", "pituitary_tumor": "pituitary"}

rows = []
t0 = time.time()
for ds_name, root in [("msoud", msoud), ("sartaj", sartaj)]:
    for split in ["Training", "Testing"]:
        sdir = os.path.join(root, split)
        for cls_dir in sorted(os.listdir(sdir)):
            cls = CLASS_MAP[cls_dir]
            d = os.path.join(sdir, cls_dir)
            for fn in sorted(os.listdir(d)):
                p = os.path.join(d, fn)
                try:
                    raw = open(p, "rb").read()
                    md5 = hashlib.md5(raw).hexdigest()
                    im = Image.open(p)
                    fmt = im.format
                    mode = im.mode
                    w, h = im.size
                    g = im.convert("L")
                    arr = np.asarray(g)
                    pix_md5 = hashlib.md5(arr.tobytes() + f"{w}x{h}".encode()).hexdigest()
                    small = np.asarray(g.resize((64, 64), Image.BILINEAR))
                    norm_md5 = hashlib.md5(small.tobytes()).hexdigest()
                    ph = imagehash.phash(g, hash_size=8)
                    dh = imagehash.dhash(g, hash_size=8)
                    lap = cv2.Laplacian(arr, cv2.CV_64F).var()
                    mean, std = float(arr.mean()), float(arr.std())
                    # fraction of near-black pixels (background)
                    dark_frac = float((arr < 10).mean())
                    rows.append(dict(
                        image_id=f"{ds_name}/{split}/{cls_dir}/{fn}", dataset=ds_name, split=split.lower(), class_dir=cls_dir,
                        label=cls, filename=fn, file_bytes=len(raw), format=fmt, color_mode=mode, width=w, height=h,
                        aspect_ratio=round(w / h, 4), md5_file=md5, md5_pixels=pix_md5, md5_pixels_64=norm_md5,
                        phash=str(ph), dhash=str(dh), mean_intensity=round(mean, 3), std_intensity=round(std, 3),
                        laplacian_var=round(float(lap), 3), dark_fraction=round(dark_frac, 4), read_error="",
                    ))
                except Exception as e:
                    rows.append(dict(image_id=f"{ds_name}/{split}/{cls_dir}/{fn}", dataset=ds_name, split=split.lower(),
                                     class_dir=cls_dir, label=cls, filename=fn, read_error=str(e)[:200]))
            print(ds_name, split, cls_dir, "done", len(rows), f"{time.time()-t0:.0f}s", flush=True)

meta = pd.DataFrame(rows)
meta.insert(0, "idx", range(len(meta)))
print("images:", len(meta), "read errors:", (meta["read_error"] != "").sum())

# ---- duplicate detection -------------------------------------------------
ok = meta[meta["read_error"] == ""].copy()
pairs = []
# exact file / exact pixel duplicates via grouping
for col, kind in [("md5_file", "exact_file"), ("md5_pixels", "exact_pixels"), ("md5_pixels_64", "exact_64px")]:
    for key, grp in ok.groupby(col):
        if len(grp) > 1:
            ids = grp["idx"].tolist()
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    pairs.append((ids[i], ids[j], kind, 0))
# near duplicates by pHash hamming distance (<= 6) using bucketed comparison
ph_int = {r.idx: int(str(r.phash), 16) for r in ok.itertuples()}
ids = list(ph_int.keys())
vals = np.array([ph_int[i] for i in ids], dtype=np.uint64)
# brute force with numpy: 10k x 10k = 1e8 xor popcounts -> do in chunks
def popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)
THRESH = 6
near = set()
n = len(vals)
for s in range(0, n, 500):
    chunk = vals[s:s + 500]
    d = popcount64(chunk[:, None] ^ vals[None, :])
    ii, jj = np.where(d <= THRESH)
    for a, b in zip(ii, jj):
        ga, gb = s + a, b
        if ga < gb:
            near.add((ids[ga], ids[gb], int(d[a, b])))
print("near-duplicate pairs (phash<=%d):" % THRESH, len(near))
exact_keys = {(a, b) for a, b, k, _ in pairs}
for a, b, dist in near:
    if (a, b) not in exact_keys:
        pairs.append((a, b, "near_phash", dist))
pairs_df = pd.DataFrame(pairs, columns=["idx_a", "idx_b", "match_type", "phash_distance"])
# keep strongest match type per pair
rank = {"exact_file": 0, "exact_pixels": 1, "exact_64px": 2, "near_phash": 3}
pairs_df["rank"] = pairs_df["match_type"].map(rank)
pairs_df = pairs_df.sort_values("rank").drop_duplicates(["idx_a", "idx_b"]).drop(columns="rank")
# recompute phash distance for all pairs
pairs_df["phash_distance"] = [bin(ph_int[a] ^ ph_int[b]).count("1") for a, b in zip(pairs_df.idx_a, pairs_df.idx_b)]
m = meta.set_index("idx")
for side in ["a", "b"]:
    for c in ["image_id", "dataset", "split", "label"]:
        pairs_df[f"{c}_{side}"] = m.loc[pairs_df[f"idx_{side}"], c].values
pairs_df["same_dataset"] = pairs_df.dataset_a == pairs_df.dataset_b
pairs_df["same_split"] = pairs_df.split_a == pairs_df.split_b
pairs_df["same_label"] = pairs_df.label_a == pairs_df.label_b
def relation(r):
    if r.same_dataset:
        return f"{r.dataset_a}: {'within ' + r.split_a if r.same_split else 'train<->test'}"
    return f"cross-dataset: msoud {r.split_a if r.dataset_a=='msoud' else r.split_b} <-> sartaj {r.split_b if r.dataset_b=='sartaj' else r.split_a}"
pairs_df["relation"] = pairs_df.apply(relation, axis=1)
pairs_df = pairs_df.sort_values(["match_type", "idx_a", "idx_b"]).reset_index(drop=True)
pairs_df.insert(0, "pair_id", range(1, len(pairs_df) + 1))
print("total duplicate pairs:", len(pairs_df))
print(pairs_df.match_type.value_counts().to_string())

# ---- union-find groups ------------------------------------------------------
parent = {i: i for i in meta["idx"]}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)
for a, b in zip(pairs_df.idx_a, pairs_df.idx_b):
    union(a, b)
meta["dup_group_id"] = [find(i) for i in meta["idx"]]
gsize = meta.groupby("dup_group_id")["idx"].transform("size")
meta["dup_group_size"] = gsize
meta["has_duplicate"] = gsize > 1
# per-image flags
exact_ids = set(pairs_df.loc[pairs_df.match_type != "near_phash", "idx_a"]) | set(pairs_df.loc[pairs_df.match_type != "near_phash", "idx_b"])
meta["has_exact_duplicate"] = meta["idx"].isin(exact_ids)
# cross split / cross dataset leakage flags
def flag(cond_pairs):
    s = set(cond_pairs.idx_a) | set(cond_pairs.idx_b)
    return meta["idx"].isin(s)
meta["leak_msoud_train_test"] = flag(pairs_df[(pairs_df.same_dataset) & (pairs_df.dataset_a == "msoud") & (~pairs_df.same_split)])
meta["leak_sartaj_train_test"] = flag(pairs_df[(pairs_df.same_dataset) & (pairs_df.dataset_a == "sartaj") & (~pairs_df.same_split)])
meta["in_both_datasets"] = flag(pairs_df[~pairs_df.same_dataset])
meta["label_conflict"] = flag(pairs_df[~pairs_df.same_label])
# group table
grp = meta[meta.has_duplicate].groupby("dup_group_id").agg(
    group_size=("idx", "size"), n_msoud=("dataset", lambda s: (s == "msoud").sum()), n_sartaj=("dataset", lambda s: (s == "sartaj").sum()),
    labels=("label", lambda s: "|".join(sorted(set(s)))), n_labels=("label", "nunique"),
    splits=("split", lambda s: "|".join(sorted(set(s)))), image_ids=("image_id", lambda s: "|".join(s))).reset_index()
# ---- summaries ---------------------------------------------------------------
summ = []
def add(name, desc, value):
    summ.append(dict(metric=name, description=desc, value=value))
for ds in ["msoud", "sartaj"]:
    sub = meta[meta.dataset == ds]
    add(f"{ds}_images", f"Images in {ds}", len(sub))
    add(f"{ds}_images_with_any_duplicate", f"{ds} images having at least one exact or near duplicate anywhere", int(sub.has_duplicate.sum()))
    add(f"{ds}_images_with_exact_duplicate", f"{ds} images having an exact (file or pixel) duplicate anywhere", int(sub.has_exact_duplicate.sum()))
    within = pairs_df[(pairs_df.same_dataset) & (pairs_df.dataset_a == ds)]
    add(f"{ds}_pairs_within_training", f"Duplicate pairs with both images in {ds} Training", int((within.same_split & (within.split_a == "training")).sum()))
    add(f"{ds}_pairs_within_testing", f"Duplicate pairs with both images in {ds} Testing", int((within.same_split & (within.split_a == "testing")).sum()))
    add(f"{ds}_pairs_train_test", f"Duplicate pairs linking {ds} Training to {ds} Testing (leakage)", int((~within.same_split).sum()))
    test = sub[sub.split == "testing"]
    add(f"{ds}_testing_images_leaked_from_training", f"{ds} Testing images that have a duplicate in {ds} Training", int(test[f"leak_{ds}_train_test"].sum()))
    add(f"{ds}_testing_images_leaked_pct", f"Share of {ds} Testing images with a duplicate in {ds} Training (%)", round(100 * test[f"leak_{ds}_train_test"].mean(), 2))
    add(f"{ds}_label_conflicts", f"{ds} images whose duplicate carries a different label", int(sub.label_conflict.sum()))
cross = pairs_df[~pairs_df.same_dataset]
add("cross_dataset_pairs", "Duplicate pairs linking msoud to sartaj", len(cross))
add("sartaj_images_also_in_msoud", "sartaj images with a duplicate in msoud", int(meta[(meta.dataset == "sartaj")].in_both_datasets.sum()))
add("sartaj_images_also_in_msoud_pct", "Share of sartaj images with a duplicate in msoud (%)", round(100 * meta[(meta.dataset == "sartaj")].in_both_datasets.mean(), 2))
st = meta[(meta.dataset == "sartaj") & (meta.split == "testing")]
mt = set(cross.loc[cross.dataset_a == "msoud", "idx_a"]) | set(cross.loc[cross.dataset_b == "msoud", "idx_b"])
# sartaj testing images with duplicate in msoud TRAINING specifically (the paper's "unseen Dataset-2" check)
cr = cross.copy()
cr["msoud_split"] = np.where(cr.dataset_a == "msoud", cr.split_a, cr.split_b)
cr["sartaj_idx"] = np.where(cr.dataset_a == "sartaj", cr.idx_a, cr.idx_b)
cr["sartaj_split"] = np.where(cr.dataset_a == "sartaj", cr.split_a, cr.split_b)
s_in_mtrain = set(cr.loc[cr.msoud_split == "training", "sartaj_idx"])
add("sartaj_images_in_msoud_training", "sartaj images (any split) with a duplicate in msoud Training", len(s_in_mtrain))
add("sartaj_images_in_msoud_training_pct", "Share of all sartaj images duplicated in msoud Training (%)", round(100 * len(s_in_mtrain) / (meta.dataset == "sartaj").sum(), 2))
add("sartaj_testing_images_in_msoud_training", "sartaj Testing images with a duplicate in msoud Training", len(s_in_mtrain & set(st.idx)))
add("total_images", "Images in both datasets", len(meta))
add("total_duplicate_pairs", "All duplicate pairs (exact + near)", len(pairs_df))
add("unique_image_groups", "Distinct images after merging duplicate groups (both datasets)", int(meta.dup_group_id.nunique()))
add("phash_threshold", "Max pHash Hamming distance counted as near-duplicate", THRESH)
summary = pd.DataFrame(summ)
print(summary.to_string())
cls = meta.groupby(["dataset", "split", "label"]).agg(images=("idx", "size"), with_duplicate=("has_duplicate", "sum"),
                                                    leaked_from_other_split=("leak_msoud_train_test", "sum")).reset_index()
cls.loc[cls.dataset == "sartaj", "leaked_from_other_split"] = meta[meta.dataset == "sartaj"].groupby(["split", "label"])["leak_sartaj_train_test"].sum().values
cls["in_both_datasets"] = meta.groupby(["dataset", "split", "label"])["in_both_datasets"].sum().values
meta.to_csv(os.path.join(out, "image_metadata.csv"), index=False)
pairs_df.to_csv(os.path.join(out, "duplicate_pairs.csv"), index=False)
grp.to_csv(os.path.join(out, "duplicate_groups.csv"), index=False)
summary.to_csv(os.path.join(out, "leakage_summary.csv"), index=False)
cls.to_csv(os.path.join(out, "class_distribution.csv"), index=False)
print("written to", out, f"{time.time()-t0:.0f}s")
