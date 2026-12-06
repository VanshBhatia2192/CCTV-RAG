"""Person re-identification on the live CAMPUS index (UCLA multi-view tracking data), scored against its ground truth.

CAMPUS annotations give every person one ID across all cameras of a scene (view-*.txt: track_id xmin ymin xmax ymax
frame lost occluded generated label, original 1920x1080 pixels, frames from 0). Each indexed CAMPUS person track is
matched to them frame by frame (IoU >= 0.5, lost boxes ignored); a track gets the majority ID when it matches on at
least 3 frames and half of them. Queries are labelled tracks whose person also appears on another camera; the gallery
is every labelled CAMPUS person track on other cameras. R@1 / R@5 / mAP per variant:

  api            src/gait/reid.rank() as the UI calls it (appearance + gait where indexed, mode "any")
  cos_ft         fine-tuned person CLIP (person_ft) cosine, whole CAMPUS gallery
  cos_ft_scene   ... only the query's scene
  cos_ft_win{T}  ... same scene and within T seconds on the synchronised clock (scene folders hold cam_offsets.txt)

    QDRANT_URL=http://localhost:6335 python -m eval.gait.eval_reid_campus [--api-queries 300]
"""
import argparse, json, random, re, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from src.index.sql_db import connect
from src.index import clock as CK
from eval.vehicle.eval_reid_cityflow import iou, dims, vectors, metrics


def label_tracks(db, dataset):
    rows = [dict(r) for r in db.execute(
        "SELECT t.id, t.path_json, t.fps, t.start_s, t.end_s, ch.camera, ch.source, ch.path AS chunk_path, ch.start_s AS cs "
        "FROM tracks t JOIN chunks ch ON ch.id=t.chunk_id WHERE t.kind='person' AND ch.dataset=?", (dataset,))]
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    lab, meta = {}, {}
    for src, rs in by_src.items():
        scene = Path(src).parent.name
        gt = defaultdict(list)
        gtf = Path(src).with_suffix(".txt")
        if gtf.exists():
            for line in open(gtf):
                p = line.split()
                if len(p) < 6 or p[6:7] == ["1"]:            # lost: outside the view
                    continue
                gid, x0, y0, x1, y1, fr = int(p[0]), *map(float, p[1:5]), int(p[5])
                gt[fr].append((gid, (x0, y0, x1, y1)))
        ow, oh = dims(src); cw, chh = dims(rs[0]["chunk_path"])
        sx, sy = ow / cw, oh / chh
        import cv2
        cap = cv2.VideoCapture(str(src)); ofps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release()
        for r in rs:
            c0 = CK.clock(src, r["start_s"])
            meta[r["id"]] = dict(scene=scene, cam=r["camera"], clock=None if c0 is None else (c0[0], c0[1], c0[1] + r["end_s"] - r["start_s"]))
            if not gt:
                continue
            votes = Counter()
            for f, cx, cy, bh, bw in json.loads(r["path_json"] or "[]"):
                t = r["cs"] + f / (r["fps"] or ofps)
                gf = int(round(t * ofps))
                box = ((cx - bw / 2) * sx, (cy - bh / 2) * sy, (cx + bw / 2) * sx, (cy + bh / 2) * sy)
                best = max(((iou(box, b), gid) for gid, b in gt.get(gf, [])), default=(0, None))
                if best[0] >= 0.5:
                    votes[best[1]] += 1
            if votes:
                gid, c = votes.most_common(1)[0]
                if c >= 3 and c >= 0.5 * sum(votes.values()):
                    lab[r["id"]] = (scene, gid)                 # IDs are per scene
    return lab, meta


def main(a):
    db = connect()
    t = time.time()
    lab, meta = label_tracks(db, a.dataset)
    print(f"labelled {len(lab)} of {len(meta)} {a.dataset} person tracks in {time.time() - t:.0f}s", flush=True)
    ids = sorted(lab)
    pos = {i: {j for j in ids if j != i and lab[j] == lab[i] and meta[j]["cam"] != meta[i]["cam"]} for i in ids}
    queries = [i for i in ids if pos[i]]
    print(f"queries with the same person on another camera: {len(queries)}", flush=True)
    M = vectors("person_ft", ids)
    rep = {"labelled_tracks": len(lab), "queries": len(queries), "variants": {}}
    cos = lambda q, cand: [float(M[q] @ M[c]) if q in M and c in M else -1.0 for c in cand]

    def run(name, keep):
        lists = []
        for q in queries:
            cand = [j for j in ids if meta[j]["cam"] != meta[q]["cam"] and keep(q, j)]
            sc = cos(q, cand)
            lists.append(([c for _, c in sorted(zip(sc, cand), key=lambda x: -x[0])], pos[q]))
        rep["variants"][name] = m = metrics(lists)
        print(f"  {name:16s} R1 {m['R1']:5.1f} R5 {m['R5']:5.1f} mAP {m['mAP']:5.1f} (n={m['n']})", flush=True)

    run("cos_ft", lambda q, j: True)
    run("cos_ft_scene", lambda q, j: meta[j]["scene"] == meta[q]["scene"])
    for T in a.windows:
        def win(q, j, T=T):
            g = CK.gap(meta[q]["clock"], meta[j]["clock"])
            return g is not None and g <= T
        run(f"cos_ft_win{T}", win)

    from src.gait import reid
    random.seed(0)
    sample = random.sample(queries, min(a.api_queries, len(queries)))
    lists, lat = [], []
    for q in sample:
        t = time.time()
        try:
            res = reid.rank(q, k=2000, mode="any")["results"]
        except KeyError:
            continue
        lat.append(time.time() - t)
        lists.append(([r["track_row"] for r in res if r["track_row"] in lab], pos[q]))
    m = metrics(lists); m["median_latency_s"] = round(float(np.median(lat)), 2) if lat else None
    rep["variants"]["api"] = m
    print(f"  {'api':16s} R1 {m['R1']:5.1f} R5 {m['R5']:5.1f} mAP {m['mAP']:5.1f} (n={m['n']})  {m['median_latency_s']}s", flush=True)
    Path(a.report).write_text(json.dumps(rep, indent=1)); print("wrote", a.report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="campus")
    ap.add_argument("--windows", type=float, nargs="+", default=[0, 2, 5, 15, 60])
    ap.add_argument("--api-queries", type=int, default=300)
    ap.add_argument("--report", default="outputs/reports/eval_person_reid_campus.json")
    main(ap.parse_args())
