"""Export reconstructions, evaluation and search index for the static web viewer (web/).

web/data/index.json            sequences, metrics, edge bench, precomputed query vectors
web/data/<seq>/scene.json      keyframes: aligned pose, GT, error, quality, thumb
web/data/<seq>/points.bin      float32 xyz[N*3] then uint8 rgb[N*3]  (GT world frame)
web/data/<seq>/emb.bin         float16 CLIP image embeddings [K*512], keyframe order
web/data/<seq>/t/<idx>.jpg     thumbnails
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image

import embed
import tum

ROOT = Path(__file__).resolve().parents[1]
RUN = os.environ.get("WS_RUN", "v2")
RES, DATA, WEB = ROOT / "results" / RUN, ROOT / "data", ROOT / "web" / "data"
BASE = ROOT / "results" / "v1"   # baseline shown next to the main run
MAX_POINTS = 40000

EXTRA_QUERIES = [
    "a desk with two monitors", "a laptop", "a telephone", "a pair of headphones", "a red ball",
    "a globe", "a book", "a water bottle", "a lamp", "a window", "a radiator", "a trash can",
    "a cable on the floor", "a printer", "papers on a table", "a pink object", "a toy",
    "a blank white wall", "a cluttered table", "the floor", "the ceiling", "a person",
    "a sofa", "a stuffed animal", "a yellow object", "a calibration checkerboard", "a mouse and mousepad",
    "a speaker", "a bag", "a jacket on a chair",
]


def r3(x):
    return [round(float(v), 4) for v in x]


def export_seq(out: Path) -> dict:
    seq = out.name
    dst = WEB / seq
    shutil.rmtree(dst, ignore_errors=True)
    (dst / "t").mkdir(parents=True)
    ev = json.loads((out / "eval.json").read_text())
    kfs = tum.read_keyframes(out / "keyframes.json")
    poses = json.loads((out / "poses.json").read_text())
    pf = {f["idx"]: f for f in json.loads((out / "per_frame.json").read_text())}
    have = (out / "sim3.npy").exists()
    if have:
        p = np.load(out / "sim3.npy")
        s, R, t = p[0], p[1:10].reshape(3, 3), p[10:]
    frames = []
    for k in kfs:
        f = {"i": k.idx, "t": round(k.t - kfs[0].t, 2), "n": k.name.split("/")[-1],
             "gt": r3(k.gt_xyz) if k.gt_xyz else None, "blur": round(k.blur), "tex": k.texture,
             "p": None, "R": None, "e": None}
        if have and k.name in poses:
            f["p"] = r3(s * R @ np.array(poses[k.name]["c"]) + t)
            f["R"] = r3((R @ np.array(poses[k.name]["R_cw"]).T).ravel())   # camera->world, GT frame
            f["e"] = None if pf[k.idx]["err_m"] is None else round(100 * pf[k.idx]["err_m"], 2)
        frames.append(f)
        im = Image.open(DATA / f"rgbd_dataset_{seq}" / k.name).convert("RGB")
        im.thumbnail((224, 168))
        im.save(dst / "t" / f"{k.idx}.jpg", quality=72)
    n_pts = 0
    if have and (out / "sparse").exists():
        rec = pycolmap.Reconstruction(out / "sparse")
        pts = [(p3.xyz, p3.color) for p3 in rec.points3D.values() if p3.track.length() >= 3 and p3.error < 2.0]
        if pts:
            xyz = np.array([a for a, _ in pts]); rgb = np.array([c for _, c in pts], np.uint8)
            rng = np.random.default_rng(0)
            if len(xyz) > MAX_POINTS:
                sel = rng.choice(len(xyz), MAX_POINTS, replace=False); xyz, rgb = xyz[sel], rgb[sel]
            xyz = (s * (R @ xyz.T)).T + t
            n_pts = len(xyz)
            (dst / "points.bin").write_bytes(xyz.astype(np.float32).tobytes() + rgb.tobytes())
    np.load(out / "clip.npy").astype(np.float16).tofile(dst / "emb.bin")
    (dst / "scene.json").write_text(json.dumps({"seq": seq, "n_points": n_pts, "frames": frames},
                                               separators=(",", ":")))
    return {"seq": seq, "keyframes": ev["keyframes"], "registered": ev["registered"],
            "reg_rate": round(ev["reg_rate"], 4), "verdict": ev["verdict"],
            "ate_cm": None if ev["ate_rmse_m"] is None else round(100 * ev["ate_rmse_m"], 2),
            "ate_med_cm": None if ev["ate_median_m"] is None else round(100 * ev["ate_median_m"], 2),
            "rot_deg": None if ev["rot_rmse_deg"] is None else round(ev["rot_rmse_deg"], 2),
            "path_m": round(ev["gt_path_len_m"], 2), "models": ev["sfm"]["models"],
            "points": ev["sfm"]["points3D"], "loop_pairs": ev["sfm"]["loop_pairs"],
            "seconds": ev["sfm"]["seconds"], "n_points": n_pts}


def main() -> None:
    WEB.mkdir(parents=True, exist_ok=True)
    seqs = [export_seq(p) for p in sorted(RES.iterdir()) if (p / "eval.json").exists()]
    queries = [l.strip() for l in (ROOT / "eval" / "queries.txt").read_text().splitlines() if l.strip()]
    allq = queries + [q for q in EXTRA_QUERIES if q not in queries]
    qv = embed.embed_texts(allq)
    bench = json.loads((ROOT / "results" / "edge" / "bench.json").read_text()) if (ROOT / "results" / "edge" / "bench.json").exists() else None
    hits = json.loads((RES / "search" / "judged.json").read_text()) if (RES / "search" / "judged.json").exists() else None
    base = {}
    if BASE != RES and BASE.exists():
        for p in sorted(BASE.iterdir()):
            if (p / "eval.json").exists():
                e = json.loads((p / "eval.json").read_text())
                base[p.name] = {"verdict": e["verdict"], "registered": e["registered"], "keyframes": e["keyframes"],
                                "ate_cm": None if e["ate_rmse_m"] is None else round(100 * e["ate_rmse_m"], 2)}
    idx = {"run": RUN, "baseline": base, "sequences": seqs, "queries": [{"q": q, "v": [round(float(x), 5) for x in v]} for q, v in zip(allq, qv)],
           "fixed_queries": len(queries), "bench": bench, "search_judged": hits,
           "breakdown": json.loads((RES / "breakdown.json").read_text()) if (RES / "breakdown.json").exists() else None,
           "model": f"{embed.MODEL} / {embed.PRETRAINED}"}
    (WEB / "index.json").write_text(json.dumps(idx, separators=(",", ":")))
    print(json.dumps(seqs, indent=1))


if __name__ == "__main__":
    main()
