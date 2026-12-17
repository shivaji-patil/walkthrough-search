"""Incremental SfM (COLMAP via pycolmap) on TUM keyframes with the calibrated camera held fixed.

Pairs = sequential window + CLIP loop-closure candidates. Outputs, per sequence:
  results/<seq>/keyframes.json   keyframes + GT + quality scores
  results/<seq>/clip.npy         L2-normalised CLIP image embeddings
  results/<seq>/sparse/          largest COLMAP model
  results/<seq>/poses.json       estimated camera centre + rotation per registered keyframe
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pycolmap

import embed
import tum


def run(seq_dir: Path, out: Path, period: float, window: int, keyframes: str = "fixed") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kfs = tum.load_keyframes(seq_dir, period, mode=keyframes)
    tum.save_keyframes(kfs, out / "keyframes.json")
    names = [k.name for k in kfs]

    emb = embed.embed_images([seq_dir / n for n in names])
    np.save(out / "clip.npy", emb)
    loops = embed.loop_candidates(emb)

    pairs = {(i, j) for i in range(len(names)) for j in range(i + 1, min(len(names), i + window + 1))}
    pairs |= set(loops)
    pair_file = out / "pairs.txt"
    pair_file.write_text("".join(f"{names[i]} {names[j]}\n" for i, j in sorted(pairs)))

    db = out / "database.db"
    db.unlink(missing_ok=True)
    model, params = tum.camera_for(seq_dir)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = model
    reader.camera_params = ",".join(map(str, params))
    pycolmap.extract_features(db, seq_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader)
    pycolmap.match_image_pairs(db, pairing_options=pycolmap.ImportedPairingOptions(match_list_path=str(pair_file)))

    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = False      # calibration is known: do not let BA drift it
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    opts.random_seed = 0
    sparse = out / "sparse_all"
    shutil.rmtree(sparse, ignore_errors=True)
    recs = pycolmap.incremental_mapping(db, seq_dir, sparse, opts)

    best = max(recs.values(), key=lambda r: r.num_reg_images()) if recs else None
    poses = {}
    if best is not None:
        (out / "sparse").mkdir(exist_ok=True)
        best.write(out / "sparse")
        for img in best.images.values():
            if img.has_pose:
                c = img.projection_center().ravel()
                R = img.cam_from_world().rotation.matrix()
                poses[img.name] = {"c": c.tolist(), "R_cw": R.tolist()}
    (out / "poses.json").write_text(json.dumps(poses))
    info = {
        "sequence": seq_dir.name, "keyframe_mode": keyframes, "keyframes": len(kfs), "pairs": len(pairs), "loop_pairs": len(loops),
        "models": len(recs), "registered_largest": len(poses),
        # unique image names: models can overlap, so summing num_reg_images() would double count
        "registered_all_models": len({img.name for r in recs.values() for img in r.images.values() if img.has_pose}),
        "points3D": best.num_points3D() if best else 0,
        "mean_reproj_px": best.compute_mean_reprojection_error() if best else None,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "sfm_info.json").write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seq_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--period", type=float, default=0.2, help="seconds between keyframes")
    ap.add_argument("--window", type=int, default=10, help="sequential matching window")
    ap.add_argument("--keyframes", choices=["fixed", "adaptive"], default="fixed")
    a = ap.parse_args()
    print(json.dumps(run(a.seq_dir, a.out / a.seq_dir.name.replace("rgbd_dataset_", ""), a.period, a.window,
                         a.keyframes), indent=1))
