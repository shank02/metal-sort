"""Resize raw frames to 960 px wide (JPEG q95). Labels are normalized, so they are copied unchanged."""
import pathlib, shutil, cv2
RAW, OUT = pathlib.Path("data/raw/a1"), pathlib.Path("data/work")
n = 0
for img in sorted(RAW.glob("*/images/*.jpg")):
    split = img.parent.parent.name
    (OUT / split / "images").mkdir(parents=True, exist_ok=True); (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
    im = cv2.imread(str(img)); h, w = im.shape[:2]
    im = cv2.resize(im, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / split / "images" / img.name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lab = img.parent.parent / "labels" / (img.stem + ".txt")
    if lab.exists(): shutil.copy2(lab, OUT / split / "labels" / lab.name)
    n += 1
print("resized", n, "frames to 960x%d" % round(2160 * 960 / 3840))
