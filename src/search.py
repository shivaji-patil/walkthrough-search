"""Language search over every keyframe of every reconstructed walkthrough.

    python src/search.py "a teddy bear"              # print top hits with 3D position
    python src/search.py --sheets eval/queries.txt   # contact sheets for judging hit rate
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import embed
import judged
import tum

ROOT = Path(__file__).resolve().parents[1]
RES, DATA = ROOT / "results" / os.environ.get("WS_RUN", "v2"), ROOT / "data"


def load_index():
    rows, embs = [], []
    for out in sorted(p for p in RES.iterdir() if (p / "clip.npy").exists()):
        kfs = tum.read_keyframes(out / "keyframes.json")
        poses = json.loads((out / "poses.json").read_text()) if (out / "poses.json").exists() else {}
        sim3 = np.load(out / "sim3.npy") if (out / "sim3.npy").exists() else None
        for k in kfs:
            pos = None
            if k.name in poses and sim3 is not None:
                s, R, t = sim3[0], sim3[1:10].reshape(3, 3), sim3[10:]
                pos = (s * R @ np.array(poses[k.name]["c"]) + t).round(3).tolist()
            rows.append({"seq": out.name, "name": k.name, "t": k.t, "pos": pos})
        embs.append(np.load(out / "clip.npy"))
    return rows, np.concatenate(embs)


def search(query: str, k: int = 5, rows=None, emb=None):
    if rows is None:
        rows, emb = load_index()
    q = embed.embed_texts([query])[0]
    s = emb @ q
    top = np.argsort(-s)[:k]
    return [{**rows[i], "score": float(s[i])} for i in top]


def contact_sheet(query: str, hits: list[dict], path: Path) -> None:
    W, H = 256, 192
    sheet = Image.new("RGB", (W * len(hits), H + 36), "white")
    d = ImageDraw.Draw(sheet)
    d.text((4, 2), query, fill="black")
    for i, h in enumerate(hits):
        seq_dir = DATA / ("rgbd_dataset_" + h["seq"])
        sheet.paste(Image.open(seq_dir / h["name"]).convert("RGB").resize((W, H)), (i * W, 16))
        d.text((i * W + 4, H + 20), f"{h['seq'][:22]} {h['score']:.3f}", fill="black")
    sheet.save(path, quality=85)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--sheets", type=Path, help="file of queries; writes results/search/*.jpg")
    a = ap.parse_args()
    rows, emb = load_index()
    if a.sheets:
        d = RES / "search"; d.mkdir(exist_ok=True)
        allhits = {}
        for q in [l.strip() for l in a.sheets.read_text().splitlines() if l.strip()]:
            hits = search(q, a.k, rows, emb)
            allhits[q] = hits
            contact_sheet(q, hits, d / (q.replace(" ", "_") + ".jpg"))
        (d / "hits.json").write_text(json.dumps(allhits, indent=1))
        print(f"wrote {len(allhits)} contact sheets to {d}")
        _, stale = judged.check(d)  # judged.json is hand-written and never written here
        if stale:
            print(f"WARNING: {len(stale)} hand judgement(s) in {d / 'judged.json'} no longer match the new top-5; "
                  "judge the sheets again before export_web.py will publish them:\n" + "\n".join("  - " + s for s in stale))
    else:
        for h in search(a.query, a.k, rows, emb):
            print(f"{h['score']:.3f}  {h['seq']:<40} {h['name']}  pos={h['pos']}")
