"""Overlay YOLO-seg polygons on a frame; save original | annotated side by side."""
import sys, pathlib, cv2, numpy as np
COL = {1: (200, 120, 30), 2: (30, 120, 255)}  # BGR: steel=blue-ish, copper=orange
NAME = {1: "S", 2: "C"}

def load_polys(label_path):
    out = []
    for line in pathlib.Path(label_path).read_text().splitlines():
        t = line.split()
        if t: out.append((int(t[0]), np.array(t[1:], float).reshape(-1, 2)))
    return out

def annotate(img, polys, alpha=0.40):
    h, w = img.shape[:2]; over = img.copy(); res = img.copy()
    for cid, p in polys:
        px = np.round(p * [w, h]).astype(np.int32)
        cv2.fillPoly(over, [px], COL[cid])
    res = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)
    for cid, p in polys:
        px = np.round(p * [w, h]).astype(np.int32)
        cv2.polylines(res, [px], True, COL[cid], max(2, w // 900))
        cx, cy = px.mean(0).astype(int)
        cv2.putText(res, NAME[cid], (cx - 8, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, w / 2200, (255, 255, 255), max(2, w // 1100), cv2.LINE_AA)
    return res

if __name__ == "__main__":
    img_path, out_path = sys.argv[1], sys.argv[2]
    lab = pathlib.Path(img_path).parent.parent / "labels" / (pathlib.Path(img_path).stem + ".txt")
    img = cv2.imread(img_path); polys = load_polys(lab)
    ann = annotate(img, polys)
    sc = 1280 / img.shape[1]
    pair = np.hstack([cv2.resize(img, None, fx=sc, fy=sc), cv2.resize(ann, None, fx=sc, fy=sc)])
    cv2.imwrite(out_path, pair); print(out_path, "objects:", len(polys))
