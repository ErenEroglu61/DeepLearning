"""Brain tumour MRI duplicate, provenance and patient-leakage audit, v2 (five datasets).
Usage: python mri_audit_v2.py <src_root> <out_dir>
<src_root> holds msoud/, sartaj/, br35h/, navoneel/, figshare/ (figshare = the 3,064 .mat files of Cheng's dataset).
Writes image_metadata.csv, duplicate_pairs.csv, duplicate_groups.csv, leakage_summary.csv, dataset_overlap_matrix.csv,
msoud_provenance.csv, patient_leakage.csv, class_distribution.csv, recommended_split_counts.csv, audit_log.json
"""
import os, sys, hashlib, json, time, itertools, collections
import numpy as np, pandas as pd
from PIL import Image
import imagehash, cv2, h5py

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
CLASS_MAP = {"glioma": "glioma", "glioma_tumor": "glioma", "meningioma": "meningioma", "meningioma_tumor": "meningioma", "notumor": "notumor", "no_tumor": "notumor",
             "pituitary": "pituitary", "pituitary_tumor": "pituitary", "yes": "tumor_unspecified", "no": "notumor"}
FIG_LABEL = {1: "meningioma", 2: "glioma", 3: "pituitary"}
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

# ---------------- enumerate images ----------------
items = []   # (dataset, split, class_dir, label, image_id, loader_key, patient_id)
def walk_split_class(ds, root):
    for split in ["Training", "Testing"]:
        for cls_dir in sorted(os.listdir(os.path.join(root, split))):
            for fn in sorted(os.listdir(os.path.join(root, split, cls_dir))):
                if fn.lower().endswith(IMG_EXT):
                    items.append((ds, split.lower(), cls_dir, CLASS_MAP[cls_dir], f"{ds}/{split}/{cls_dir}/{fn}", os.path.join(root, split, cls_dir, fn), ""))
walk_split_class("msoud", os.path.join(SRC, "msoud"))
walk_split_class("sartaj", os.path.join(SRC, "sartaj"))
for ds in ["br35h", "navoneel"]:
    root = os.path.join(SRC, ds)
    for dirpath, _, files in os.walk(root):
        rel = os.path.relpath(dirpath, root).replace("\\", "/")
        last = rel.split("/")[-1].lower()
        for fn in sorted(files):
            if not fn.lower().endswith(IMG_EXT): continue
            if last in ("yes", "no"):
                label = CLASS_MAP[last]
            elif "mask-rcnn" in rel.lower():
                label = "tumor_unspecified"   # Br35H Mask-RCNN folders contain tumour images (y*.jpg) with masks
            else:
                label = "unlabelled"
            split = rel.lower().replace("/", "_") if rel != "." else "root"
            items.append((ds, split, rel, label, f"{ds}/{rel}/{fn}", os.path.join(dirpath, fn), ""))
fig_dir = os.path.join(SRC, "figshare")
for fn in sorted(os.listdir(fig_dir), key=lambda x: int(x.split(".")[0]) if x.split(".")[0].isdigit() else 0):
    if fn.endswith(".mat"):
        items.append(("figshare", "all", "", None, f"figshare/{fn}", os.path.join(fig_dir, fn), None))
print("items enumerated:", collections.Counter(i[0] for i in items), flush=True)

# ---------------- load + hash ----------------
def load_gray(ds, path):
    if ds == "figshare":
        with h5py.File(path, "r") as f:
            cj = f["cjdata"]
            arr = np.array(cj["image"]).T.astype(np.float32)
            label = FIG_LABEL[int(np.array(cj["label"]).squeeze())]
            pid = "".join(chr(int(c)) for c in np.array(cj["PID"]).squeeze())
        lo, hi = float(arr.min()), float(arr.max())
        arr8 = np.zeros_like(arr, dtype=np.uint8) if hi <= lo else ((arr - lo) / (hi - lo) * 255).round().astype(np.uint8)
        return Image.fromarray(arr8, "L"), "MAT (int16, min-max scaled)", "I;16", label, pid, os.path.getsize(path)
    im = Image.open(path)
    return im.convert("L"), im.format, im.mode, None, "", os.path.getsize(path)

rows = []
for n, (ds, split, cls_dir, label, iid, path, pid) in enumerate(items):
    try:
        g, fmt, mode, flabel, fpid, nbytes = load_gray(ds, path)
        arr = np.asarray(g); w, h = g.size
        raw_md5 = hashlib.md5(open(path, "rb").read()).hexdigest() if ds != "figshare" else ""
        rows.append(dict(image_id=iid, dataset=ds, split=split, class_dir=cls_dir, label=flabel or label, patient_id=fpid or "", file_bytes=nbytes, format=fmt, color_mode=mode, width=w, height=h,
                         md5_file=raw_md5, md5_pixels=hashlib.md5(arr.tobytes() + f"{w}x{h}".encode()).hexdigest(), md5_pixels_64=hashlib.md5(np.asarray(g.resize((64, 64), Image.BILINEAR)).tobytes()).hexdigest(),
                         phash=str(imagehash.phash(g, hash_size=8)), dhash=str(imagehash.dhash(g, hash_size=8)), mean_intensity=round(float(arr.mean()), 3), std_intensity=round(float(arr.std()), 3),
                         laplacian_var=round(float(cv2.Laplacian(arr, cv2.CV_64F).var()), 3), dark_fraction=round(float((arr < 10).mean()), 4), read_error=""))
    except Exception as e:
        rows.append(dict(image_id=iid, dataset=ds, split=split, class_dir=cls_dir, label=label, patient_id="", read_error=str(e)[:200]))
    if n % 2000 == 0: print("hashed", n, "/", len(items), f"{time.time()-t0:.0f}s", flush=True)
meta = pd.DataFrame(rows); meta.insert(0, "idx", range(len(meta)))
meta["label"] = meta["label"].fillna("unlabelled")
print("images:", len(meta), "| read errors:", int((meta.read_error != "").sum()), flush=True)

# ---------------- pairs ----------------
ok = meta[meta.read_error == ""]
pairs = {}
def addp(a, b, kind, rank):
    k = (min(a, b), max(a, b))
    if k not in pairs or pairs[k][1] > rank: pairs[k] = (kind, rank)
for col, kind, rank in [("md5_file", "exact_file", 0), ("md5_pixels", "exact_pixels", 1), ("md5_pixels_64", "exact_64px", 2)]:
    sub = ok[ok[col].astype(str).str.len() > 0]
    for _, grp in sub.groupby(col):
        if len(grp) > 1:
            ids = grp.idx.tolist()
            for a, b in itertools.combinations(ids, 2): addp(a, b, kind, rank)
ids = ok.idx.to_numpy(); vals = np.array([int(h, 16) for h in ok.phash], dtype=np.uint64)
def popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)
for s in range(0, len(vals), 400):
    d = popcount64(vals[s:s + 400][:, None] ^ vals[None, :])
    ii, jj = np.where(d <= 6)
    for a, b in zip(ii, jj):
        ga = s + a
        if ga < b: addp(int(ids[ga]), int(ids[b]), "near_phash", 3)
print("pairs:", len(pairs), f"{time.time()-t0:.0f}s", flush=True)
ph = dict(zip(ok.idx, vals))
P = pd.DataFrame([(a, b, k) for (a, b), (k, _) in pairs.items()], columns=["idx_a", "idx_b", "match_type"])
P["phash_distance"] = [bin(int(ph[a]) ^ int(ph[b])).count("1") for a, b in zip(P.idx_a, P.idx_b)]
P["tier"] = np.where(P.match_type.isin(["exact_file", "exact_pixels"]), "exact", np.where((P.match_type == "exact_64px") | (P.phash_distance <= 4), "near_high", "near_possible"))
M = meta.set_index("idx")
for side in "ab":
    for c in ["image_id", "dataset", "split", "label", "patient_id"]:
        P[f"{c}_{side}"] = M.loc[P[f"idx_{side}"], c].values
def compatible(a, b):
    if a == b or "unlabelled" in (a, b): return True
    if "tumor_unspecified" in (a, b): return "notumor" not in (a, b)
    return False
P["labels_compatible"] = [compatible(a, b) for a, b in zip(P.label_a, P.label_b)]
P["same_dataset"] = P.dataset_a == P.dataset_b
P["same_split"] = P.split_a == P.split_b
P["same_label"] = P.label_a == P.label_b
P["relation"] = np.where(P.same_dataset, P.dataset_a + ": " + np.where(P.same_split, "within " + P.split_a, "train<->test"), "cross-dataset: " + P.dataset_a + " <-> " + P.dataset_b)
P["same_patient_figshare"] = np.where((P.dataset_a == "figshare") & (P.dataset_b == "figshare"), (P.patient_id_a.astype(str) == P.patient_id_b.astype(str)), None)
P = P.sort_values(["tier", "idx_a", "idx_b"]).reset_index(drop=True); P.insert(0, "pair_id", range(1, len(P) + 1))

# ---------------- groups per tier, with patient propagation ----------------
def uf(n, edges):
    parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb: parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])
TIERS = {"exact": ["exact"], "phash4": ["exact", "near_high"], "phash6": ["exact", "near_high", "near_possible"]}
for t, tl in TIERS.items():
    sub = P[P.tier.isin(tl)]
    meta[f"group_{t}"] = uf(len(meta), zip(sub.idx_a, sub.idx_b))
    meta[f"has_dup_{t}"] = meta.groupby(f"group_{t}").idx.transform("size") > 1
# propagate figshare patient ids through phash4 groups
fig_pid = meta[meta.dataset == "figshare"].groupby("group_phash4").patient_id.agg(lambda s: "|".join(sorted(set(s))))
meta["matched_figshare_patient"] = meta.group_phash4.map(fig_pid).fillna("")
meta["matched_figshare_label"] = meta.group_phash4.map(meta[meta.dataset == "figshare"].groupby("group_phash4").label.agg(lambda s: "|".join(sorted(set(s))))).fillna("")

# ---------------- summaries ----------------
DS = ["msoud", "sartaj", "br35h", "navoneel", "figshare"]
summ = []
def add(tier, metric, desc, val): summ.append(dict(tier=tier, metric=metric, description=desc, value=val))
for t, tl in TIERS.items():
    sub = P[P.tier.isin(tl)]
    add(t, "duplicate_pairs", "Duplicate pairs", len(sub))
    add(t, "distinct_images_all", "Distinct images across all five datasets", int(meta[f"group_{t}"].nunique()))
    for ds in DS:
        m = meta[meta.dataset == ds]
        add(t, f"{ds}_images", f"Images in {ds}", len(m))
        add(t, f"{ds}_distinct", f"Distinct images within {ds}", int(m[f"group_{t}"].nunique()))
        if ds in ("msoud", "sartaj"):
            ws = sub[(sub.dataset_a == ds) & (sub.dataset_b == ds) & (sub.split_a != sub.split_b)]
            leak_ids = set(ws.idx_a) | set(ws.idx_b)
            te = m[m.split == "testing"]
            add(t, f"{ds}_testing_leaked", f"{ds} Testing images with a duplicate in {ds} Training", int(te.idx.isin(leak_ids).sum()))
            add(t, f"{ds}_testing_leaked_pct", f"Share of {ds} Testing images with a duplicate in {ds} Training (%)", round(100 * te.idx.isin(leak_ids).mean(), 2))
            add(t, f"{ds}_testing_images_leaked", f"v1 name of {ds}_testing_leaked", int(te.idx.isin(leak_ids).sum()))
            add(t, f"{ds}_testing_images_leaked_pct", f"v1 name of {ds}_testing_leaked_pct", round(100 * te.idx.isin(leak_ids).mean(), 2))
        conf = sub[(sub.dataset_a == ds) | (sub.dataset_b == ds)]
        conf = conf[~conf.labels_compatible]
        add(t, f"{ds}_label_conflicts", f"{ds} images whose duplicate (any dataset) has an incompatible label", int(m.idx.isin(set(conf.idx_a) | set(conf.idx_b)).sum()))
summary = pd.DataFrame(summ)

# overlap matrix at phash4: share of row dataset's images that have a duplicate in column dataset
g4 = meta.groupby("group_phash4").dataset.agg(lambda s: set(s))
memb = meta.group_phash4.map(g4)
ov = pd.DataFrame(index=DS, columns=DS, dtype=float)
for a in DS:
    m = meta.dataset == a
    for b in DS:
        if a == b:
            gs = meta[m].groupby("group_phash4").idx.transform("size")
            ov.loc[a, b] = round(100 * (gs > 1).mean(), 2)
        else:
            ov.loc[a, b] = round(100 * memb[m].map(lambda s: b in s).mean(), 2)
ov.index.name = "share_of_row_dataset_found_in"
ov.to_csv(os.path.join(OUT, "dataset_overlap_matrix.csv"))

# Msoud provenance: first matching source in priority order
ms = meta[meta.dataset == "msoud"].copy()
def prov(s):
    for src in ["figshare", "sartaj", "br35h", "navoneel"]:
        if src in s: return src
    return "not found in the four other datasets"
ms["provenance"] = memb[ms.index].map(prov).values
pv = ms.groupby(["split", "label", "provenance"]).size().rename("images").reset_index()
pv.to_csv(os.path.join(OUT, "msoud_provenance.csv"), index=False)
meta["msoud_provenance"] = ""
meta.loc[ms.index, "msoud_provenance"] = ms.provenance.values

# patient-level leakage inside Msoud and SARTAJ (patients via figshare matches)
pl = []
for ds in ["msoud", "sartaj"]:
    m = meta[(meta.dataset == ds) & (meta.matched_figshare_patient != "")]
    tr_p = set(p for s in m[m.split == "training"].matched_figshare_patient for p in s.split("|"))
    te = m[m.split == "testing"]
    te_pat = te.matched_figshare_patient.map(lambda s: bool(set(s.split("|")) & tr_p))
    te_dup = meta.loc[te.index, "idx"].isin(set(P[P.tier.isin(["exact", "near_high"]) & (P.dataset_a == ds) & (P.dataset_b == ds) & (P.split_a != P.split_b)][["idx_a", "idx_b"]].values.ravel()))
    all_te = meta[(meta.dataset == ds) & (meta.split == "testing")]
    pl.append(dict(dataset=ds, testing_images=len(all_te), testing_images_traced_to_figshare=len(te), traced_patients_in_testing=len(set(p for s in te.matched_figshare_patient for p in s.split("|"))),
                   testing_images_whose_patient_is_in_training=int(te_pat.sum()), of_which_not_image_duplicates=int((te_pat & ~te_dup.values).sum()),
                   share_of_traced_testing_images_with_patient_in_training_pct=round(100 * te_pat.mean(), 2) if len(te) else None))
pl = pd.DataFrame(pl); pl.to_csv(os.path.join(OUT, "patient_leakage.csv"), index=False)

# v1-compatible flags (pHash<=4 tier)
q = P[P.tier.isin(["exact", "near_high"])]
lt = q[q.same_dataset & ~q.same_split & q.dataset_a.isin(["msoud", "sartaj"])]
meta["leak_train_test"] = meta.idx.isin(set(lt.idx_a) | set(lt.idx_b))
ms_sa = q[((q.dataset_a == "msoud") & (q.dataset_b == "sartaj")) | ((q.dataset_a == "sartaj") & (q.dataset_b == "msoud"))]
meta["in_both_datasets"] = meta.idx.isin(set(ms_sa.idx_a) | set(ms_sa.idx_b)) & meta.dataset.isin(["msoud", "sartaj"])
ms_tr = set(meta[(meta.dataset == "msoud") & (meta.split == "training")].idx)
s_in = set(ms_sa.idx_b[ms_sa.idx_a.isin(ms_tr)]) | set(ms_sa.idx_a[ms_sa.idx_b.isin(ms_tr)])
meta["sartaj_in_msoud_training"] = (meta.dataset == "sartaj") & meta.idx.isin(s_in)
inc = q[~q.labels_compatible]
meta["label_conflict"] = meta.idx.isin(set(inc.idx_a) | set(inc.idx_b))
meta["clean_test_original"] = meta.dataset.isin(["msoud", "sartaj"]) & (meta.split == "testing") & ~meta.leak_train_test
for ds in ["msoud", "sartaj"]:
    m = meta[(meta.dataset == ds) & (meta.matched_figshare_patient != "")]
    trp = set(x for v in m[m.split == "training"].matched_figshare_patient for x in v.split("|"))
    meta.loc[m.index, "patient_in_training"] = m.matched_figshare_patient.map(lambda v: bool(set(v.split("|")) & trp)).values
meta["patient_in_training"] = meta.get("patient_in_training", False)
meta["patient_in_training"] = meta["patient_in_training"].fillna(False).astype(bool)
meta["clean_test_patient_level"] = meta.clean_test_original & ~meta.patient_in_training
sa = meta[meta.dataset == "sartaj"]; sat = sa[sa.split == "testing"]
summary = pd.concat([summary, pd.DataFrame([
    dict(tier="phash4", metric="sartaj_images_also_in_msoud_pct", description="Share of SARTAJ images found in Msoud (%)", value=round(100 * sa.in_both_datasets.mean(), 2)),
    dict(tier="phash4", metric="sartaj_images_in_msoud_training_pct", description="Share of SARTAJ images found in Msoud Training (%)", value=round(100 * sa.sartaj_in_msoud_training.mean(), 2)),
    dict(tier="phash4", metric="sartaj_testing_images_in_msoud_training_pct", description="Share of SARTAJ Testing images found in Msoud Training (%)", value=round(100 * sat.sartaj_in_msoud_training.mean(), 2)),
    dict(tier="phash4", metric="msoud_clean_test_patient_level", description="Msoud Testing images with no image duplicate and no traced patient in Training", value=int(meta[(meta.dataset == "msoud") & meta.clean_test_patient_level].shape[0])),
])], ignore_index=True)
fp = P[(P.dataset_a == "figshare") & (P.dataset_b == "figshare")]
calib = {t: dict(pairs=int((fp.tier == t).sum()), same_patient_share=(round(float(fp[fp.tier == t].same_patient_figshare.astype(bool).mean()), 3) if (fp.tier == t).any() else None)) for t in ["exact", "near_high", "near_possible"]}

# recommended split: group by phash4 duplicates AND figshare patient
key = meta.group_phash4.astype(str)
pid_first = meta.matched_figshare_patient.str.split("|").str[0]
edges = []
for p_, g in meta[pid_first != ""].groupby(pid_first):
    ix = g.idx.tolist(); edges += [(ix[0], j) for j in ix[1:]]
for g_, grp in meta.groupby("group_phash4"):
    ix = grp.idx.tolist(); edges += [(ix[0], j) for j in ix[1:]]
meta["leakfree_group"] = uf(len(meta), edges)
rng = np.random.default_rng(42); meta["recommended_split"] = ""
for ds in DS:
    sub = meta[meta.dataset == ds]
    glab = sub.groupby("leakfree_group").label.agg(lambda s: s.mode().iloc[0]); gsz = sub.groupby("leakfree_group").size()
    assign = {}
    for lab in sorted(glab.unique()):
        gids = glab[glab == lab].index.to_numpy().copy(); rng.shuffle(gids)
        cum = np.cumsum(gsz.loc[gids].to_numpy()) / gsz.loc[gids].sum()
        for gid, c in zip(gids, cum): assign[gid] = "train" if c <= 0.8 else ("validation" if c <= 0.9 else "test")
    meta.loc[sub.index, "recommended_split"] = sub.leakfree_group.map(assign).values
meta.groupby(["dataset", "recommended_split", "label"]).size().reset_index(name="images").to_csv(os.path.join(OUT, "recommended_split_counts.csv"), index=False)
meta.groupby(["dataset", "split", "label"]).agg(images=("idx", "size"), with_duplicate=("has_dup_phash4", "sum"), distinct=("group_phash4", "nunique")).reset_index().to_csv(os.path.join(OUT, "class_distribution.csv"), index=False)
grp = meta[meta.has_dup_phash4].groupby("group_phash4").agg(group_size=("idx", "size"), datasets=("dataset", lambda s: "|".join(sorted(set(s)))), labels=("label", lambda s: "|".join(sorted(set(s)))),
                                                           figshare_patients=("matched_figshare_patient", lambda s: "|".join(sorted({x for v in s for x in v.split("|") if x}))), image_ids=("image_id", lambda s: "|".join(s))).reset_index().rename(columns={"group_phash4": "group_id"})
grp.to_csv(os.path.join(OUT, "duplicate_groups.csv"), index=False)
P.drop(columns=["idx_a", "idx_b"]).to_csv(os.path.join(OUT, "duplicate_pairs.csv"), index=False)
summary.to_csv(os.path.join(OUT, "leakage_summary.csv"), index=False)
meta.drop(columns=["idx"]).to_csv(os.path.join(OUT, "image_metadata.csv"), index=False)
stats = dict(images=len(meta), by_dataset=meta.dataset.value_counts().to_dict(), pairs=len(P), pairs_by_tier=P.tier.value_counts().to_dict(), figshare_patients=int(meta[meta.dataset == "figshare"].patient_id.nunique()),
             overlap=ov.to_dict(), msoud_provenance_total=ms.provenance.value_counts().to_dict(), patient_leakage=pl.to_dict(orient="records"), figshare_calibration=calib, seconds=round(time.time() - t0))
json.dump(stats, open(os.path.join(OUT, "audit_log.json"), "w"), indent=1, default=str)
print(summary.pivot(index="metric", columns="tier", values="value").to_string()); print(ov.to_string()); print(ms.provenance.value_counts().to_string()); print(pl.to_string())
print("DONE", round(time.time() - t0), "s")
