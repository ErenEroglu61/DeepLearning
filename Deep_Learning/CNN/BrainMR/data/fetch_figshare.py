"""Download Cheng's figshare brain tumour dataset (article 1512427), verify sizes, extract .mat files.
Usage: python fetch_figshare.py <zip_dir> <mat_dir>
Resumable: files whose size already matches the API are skipped.
"""
import os, sys, zipfile, requests

ZD, MD = sys.argv[1], sys.argv[2]
os.makedirs(ZD, exist_ok=True); os.makedirs(MD, exist_ok=True)
H = {"User-Agent": "research dataset client"}
art = requests.get("https://api.figshare.com/v2/articles/1512427", headers=H, timeout=60).json()
for f in art["files"]:
    path = os.path.join(ZD, f"f_{f['id']}")
    if os.path.exists(path) and os.path.getsize(path) == f["size"]:
        print("ok      ", f["name"], flush=True)
    else:
        for attempt in range(4):
            with requests.get(f["download_url"], headers=H, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(path, "wb") as out:
                    for chunk in r.iter_content(1 << 20): out.write(chunk)
            if os.path.getsize(path) == f["size"]:
                print("fetched ", f["name"], os.path.getsize(path), flush=True); break
            print("size mismatch, retry", f["name"], os.path.getsize(path), "vs", f["size"], flush=True)
        else:
            sys.exit(f"could not download {f['name']}")
    if f["name"].endswith(".zip"):
        zipfile.ZipFile(path).extractall(MD)
    elif f["name"].endswith(".mat"):
        import shutil; shutil.copy(path, os.path.join(ZD, f["name"]))
mats = [x for x in os.listdir(MD) if x.endswith(".mat")]
print("FIGSHARE DONE: .mat files", len(mats))
