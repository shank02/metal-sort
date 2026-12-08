"""Selectively extract consecutive frames + labels from the SteelDS a1 zip.
Original member names/paths and label contents are preserved byte-for-byte.
Usage: python extract_subset.py ARCHIVE OUT_DIR SPLIT PREFIX START COUNT
  e.g. ... a1.zip data/raw train a1_train4 396 150
"""
import sys, json, zipfile, hashlib, pathlib, datetime

archive, out, split, prefix, start, count = sys.argv[1:7]
start, count = int(start), int(count)
out = pathlib.Path(out)
z = zipfile.ZipFile(archive)
members = {i.filename: i for i in z.infolist()}
rec = {"archive": pathlib.Path(archive).name, "archive_bytes": pathlib.Path(archive).stat().st_size,
       "split": split, "run_prefix": prefix, "frame_start": start, "frame_end": start + count - 1,
       "extracted_utc": datetime.datetime.utcnow().isoformat() + "Z", "frames": []}
for f in range(start, start + count):
    stem = f"{prefix}_{f:05d}"
    img = f"a1/{split}/images/{stem}.jpg"; lab = f"a1/{split}/labels/{stem}.txt"
    if img not in members: raise SystemExit(f"missing image member {img}")
    entry = {"frame_index": f, "image_member": img, "label_member": lab if lab in members else None}
    for m in (img, lab):
        if m in members:
            dest = out / m; dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(m))
    rec["frames"].append(entry)
mp = out / f"extract_{prefix}_{start}_{start+count-1}.json"
mp.write_text(json.dumps(rec, indent=1)); print("wrote", mp, len(rec["frames"]), "frames")
