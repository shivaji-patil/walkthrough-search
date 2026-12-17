"""Why did TUM's 5-term fr1 calibration register 0/95 fr1_desk keyframes in COLMAP?

Hypothesis (Codex review 1): COLMAP rejects cameras whose extra (distortion) parameters exceed
`max_extra_param` (default 1.0), and the published k3 = 1.1633 is above it.

Same keyframes and pair list as results/v1/freiburg1_desk; only the camera model and the
limit change. Also scores ATE RMSE (Sim(3)) of each run. Writes checks/calib_k3.json.  Run:  .venv/bin/python checks/calib_k3.py
"""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "src"))

import json, shutil, sys, tempfile
from pathlib import Path

import numpy as np
import pycolmap

import evaluate
import tum

ROOT = Path(__file__).resolve().parents[1]
SEQ = ROOT / "data/rgbd_dataset_freiburg1_desk"
RUN = ROOT / "results/v1/freiburg1_desk"
names = [k["name"] for k in json.loads((RUN / "keyframes.json").read_text())]
FULL = [517.3, 516.5, 318.6, 255.3, 0.2624, -0.9531, -0.0054, 0.0026, 1.1633]   # published fr1, 5 terms
OPENCV = FULL[:8]

cases = [("OPENCV (k3 dropped), default limit", "OPENCV", OPENCV, None),
         ("FULL_OPENCV, default limit 1.0", "FULL_OPENCV", FULL + [0, 0, 0], None),
         ("FULL_OPENCV, limit raised to 2.0", "FULL_OPENCV", FULL + [0, 0, 0], 2.0)]
out = {"pycolmap": pycolmap.__version__, "keyframes": len(names), "cases": []}
for label, model, params, limit in cases:
    tmp = Path(tempfile.mkdtemp())
    cam = pycolmap.Camera(model=model, width=640, height=480, params=params)
    db = tmp / "db.db"
    reader = pycolmap.ImageReaderOptions(); reader.camera_model = model
    reader.camera_params = ",".join(map(str, params))
    pycolmap.extract_features(db, SEQ, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader)
    pycolmap.match_image_pairs(db, pairing_options=pycolmap.ImportedPairingOptions(
        match_list_path=str(RUN / "pairs.txt")))
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = opts.ba_refine_principal_point = opts.ba_refine_extra_params = False
    opts.random_seed = 0
    if limit is not None:
        opts.max_extra_param = limit
        opts.mapper.max_extra_param = limit
    recs = pycolmap.incremental_mapping(db, SEQ, tmp / "sparse", opts)
    best = max((r.num_reg_images() for r in recs.values()), default=0)
    ate = None
    if best:
        rec = max(recs.values(), key=lambda r: r.num_reg_images())
        kf = {k.name: k for k in tum.read_keyframes(RUN / "keyframes.json")}
        both = [(im.projection_center().ravel(), kf[im.name].gt_xyz) for im in rec.images.values()
                if im.has_pose and kf[im.name].gt_xyz is not None]
        est, gt = np.array([e for e, _ in both]), np.array([g for _, g in both])
        sc, R, t = evaluate.umeyama(est, gt)
        ate = float(np.sqrt((np.linalg.norm((sc * (R @ est.T)).T + t - gt, axis=1) ** 2).mean()))
    bogus = cam.has_bogus_params(opts.mapper.min_focal_length_ratio, opts.mapper.max_focal_length_ratio,
                                 opts.mapper.max_extra_param)
    row = {"case": label, "model": model, "max_extra_param": opts.mapper.max_extra_param,
           "camera_flagged_bogus": bool(bogus), "models": len(recs), "registered_largest": best,
           "ate_rmse_cm": None if ate is None else round(100 * ate, 2)}
    print(row, flush=True); out["cases"].append(row)
    shutil.rmtree(tmp)
(Path(__file__).with_suffix(".json")).write_text(json.dumps(out, indent=1))
