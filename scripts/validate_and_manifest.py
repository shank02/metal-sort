"""Validate SteelDS YOLO-seg labels + images and write a lightweight manifest (no image data)."""
import json, csv, re, sys, collections, pathlib
from PIL import Image
import numpy as np

RAW = pathlib.Path("data/raw"); CLASS_NAMES = {1: "steel", 2: "copper"}  # background implicit (id 0 never appears)

def parse_label(path):
    objs, warns = [], []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        t = line.split()
        if not t: continue
        try: cid = int(t[0]); vals = [float(x) for x in t[1:]]
        except ValueError: warns.append(f"line {ln}: non-numeric"); continue
        if len(vals) % 2: warns.append(f"line {ln}: odd coordinate count"); continue
        pts = np.array(vals).reshape(-1, 2)
        if len(pts) < 3: warns.append(f"line {ln}: <3 points"); continue
        if pts.min() < 0 or pts.max() > 1: warns.append(f"line {ln}: coords out of [0,1]")
        if cid not in CLASS_NAMES: warns.append(f"line {ln}: unexpected class {cid}")
        x, y = pts[:, 0], pts[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))  # normalized shoelace
        if area == 0: warns.append(f"line {ln}: zero-area polygon")
        objs.append({"cls": cid, "n_pts": len(pts), "area_norm": float(area),
                     "bbox": [float(x.min()), float(y.min()), float(x.max()), float(y.max())]})
    return objs, warns

rows = []
for imgp in sorted(RAW.glob("a1/*/images/*.jpg")):
    split = imgp.parent.parent.name
    m = re.match(r"a1_(train\d+|val|test)_(\d+)$", imgp.stem); run, idx = m.group(1), int(m.group(2))
    labp = imgp.parent.parent / "labels" / (imgp.stem + ".txt")
    warns = []
    try:
        with Image.open(imgp) as im: im.verify()
        with Image.open(imgp) as im: w, h = im.size
    except Exception as e: w = h = None; warns.append(f"corrupt image: {e}")
    objs = []
    if labp.exists(): objs, lw = parse_label(labp); warns += lw
    else: warns.append("no label file")
    cc = collections.Counter(CLASS_NAMES.get(o["cls"], str(o["cls"])) for o in objs)
    rows.append({"filename": imgp.name, "path": str(imgp), "split": split, "run": run, "frame_index": idx,
                 "width": w, "height": h, "label_path": str(labp) if labp.exists() else "",
                 "n_objects": len(objs), "n_steel": cc.get("steel", 0), "n_copper": cc.get("copper", 0),
                 "median_poly_pts": int(np.median([o["n_pts"] for o in objs])) if objs else 0,
                 "warnings": "; ".join(warns)})
pathlib.Path("data/manifest.json").write_text(json.dumps(rows, indent=1))
with open("data/manifest.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
tot = collections.Counter(); 
for r in rows: tot["steel"] += r["n_steel"]; tot["copper"] += r["n_copper"]
print("frames:", len(rows), "| dims:", collections.Counter((r["width"], r["height"]) for r in rows))
print("objects:", dict(tot), "| frames with warnings:", sum(1 for r in rows if r["warnings"]))
for run in sorted({r["run"] for r in rows}):
    rr = [r for r in rows if r["run"] == run]
    n = [r["n_objects"] for r in rr]
    print(f" {run}: {len(rr)} frames, objs/frame min={min(n)} mean={np.mean(n):.1f} max={max(n)}, steel={sum(r['n_steel'] for r in rr)}, copper={sum(r['n_copper'] for r in rr)}")
ws = [(r["filename"], r["warnings"]) for r in rows if r["warnings"]][:10]; print("sample warnings:", ws)
