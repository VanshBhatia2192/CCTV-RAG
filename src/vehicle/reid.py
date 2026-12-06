"""Vehicle re-identification: the same vehicle on other cameras of the same dataset, ranked by the fine-tuned
vehicle appearance embedding among vehicles seen at about the same time on a synchronised clock."""
import json
import logging
import re
from pathlib import Path

import numpy as np

from src.index.sql_db import connect

logger = logging.getLogger(__name__)

COLORS = {"red", "blue", "green", "white", "black", "yellow", "silver", "gray", "orange", "brown"}
VEHICLE_CLASSES = {
    "truck": "truck", "pickup": "truck", "pickup truck": "truck",
    "car": "car", "sedan": "car", "coupe": "car", "hatchback": "car",
    "suv": "suv", "crossover": "suv", "jeep": "suv",
    "van": "van", "minivan": "van",
    "bus": "bus",
    "motorcycle": "motorcycle", "bike": "motorcycle",
}
_COLOR_BEFORE_VEHICLE = re.compile(r"\b(red|blue|green|white|black|yellow|silver|grey|gray|orange|brown)\s+"
                                   r"(?:pickup|truck|car|sedan|suv|van|vehicle|minivan|bus|automobile)\b")
WINDOW_S = 60.0     # +-seconds on the synchronised clock, tuned on CityFlow ground truth (see rank)


def _gray(c):
    return "gray" if c == "grey" else c


def extract_type(attrs, caption=None):
    """Canonical vehicle type from the attributes, else from the caption."""
    t = (attrs.get("type") or "").lower().strip()
    if t in VEHICLE_CLASSES:
        return VEHICLE_CLASSES[t]
    for k, v in VEHICLE_CLASSES.items():
        if k in t:
            return v
    if caption:
        for k, v in VEHICLE_CLASSES.items():
            if re.search(r"\b" + re.escape(k) + r"\b", caption.lower()):
                return v
    return None


def extract_color(attrs, caption=None):
    """Canonical vehicle colour from the attributes, else from the caption ("a blue sedan", then any colour word)."""
    c = _gray((attrs.get("color") or "").lower())
    if c in COLORS:
        return c
    if caption:
        low = caption.lower()
        m = _COLOR_BEFORE_VEHICLE.search(low)
        if m:
            return _gray(m.group(1))
        for word in low.split():
            w = _gray(re.sub(r"[^a-z]", "", word))
            if w in COLORS:
                return w
    return None


_EMB_CACHE = {}


def get_track_crop_embedding(crops_dir):
    """Unit appearance vector of a track's middle crop (fine-tuned vehicle CLIP, else base CLIP), cached.
    Only used for tracks that have no vector in Qdrant."""
    if not crops_dir:
        return None
    if crops_dir in _EMB_CACHE:
        return _EMB_CACHE[crops_dir]
    p = Path(crops_dir)
    files = (sorted(p.glob("*.jpg")) + sorted(p.glob("*.png"))) if p.exists() else []
    if not files:
        return None
    mid = str(files[len(files) // 2])
    try:
        import torch
        from src.captions import hybrid
        ft = hybrid.ft_model("vehicle")
        if ft is not None:
            from PIL import Image
            from src.person import t2p
            m, _, dev = ft
            with torch.no_grad():
                vec = t2p.img_feat(m, t2p.prep(Image.open(mid)).unsqueeze(0).to(dev)).float()[0].cpu().numpy()
        else:
            from src.common import clip as cutil
            vec = cutil.embed_images([mid])[0]
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        _EMB_CACHE[crops_dir] = vec
        return vec
    except Exception as e:
        logger.warning(f"could not embed crops in {crops_dir}: {e}")
        return None


def _unit_vectors(ids):
    """{track id: unit vector} from vehicle_ft, falling back to the base vehicle collection, in batches of 1000."""
    from src.index import vector_db
    vecs, want = {}, list(ids)
    for coll in ("vehicle_ft", "vehicle"):
        try:
            for s in range(0, len(want), 1000):
                for pt in vector_db.client().retrieve(coll, ids=want[s:s + 1000], with_vectors=True):
                    if pt.vector and pt.id not in vecs:
                        v = np.asarray(pt.vector, dtype=np.float32)
                        vecs[pt.id] = v / (np.linalg.norm(v) + 1e-9)
        except Exception:
            pass
        want = [i for i in want if i not in vecs]
        if not want:
            break
    return vecs


def rank(track_row, k=12, same_camera=False, use_st_filter=True, use_color_gate=False, window_s=WINDOW_S):
    """Find the same vehicle on other cameras.

    Candidates are vehicle tracks of the same dataset on other cameras; with use_st_filter, only those seen within
    window_s seconds of the query on a synchronised clock (src/index/clock.py: MEVA file timestamps, CityFlow scene +
    cam_timestamp offsets). They are ranked by the fine-tuned vehicle appearance embedding (vehicle_ft, cosine).

    Measured on CityFlow ground truth (eval/vehicle/eval_reid_cityflow.py; S02 = scene held out from vehicle_ft
    training, 263 queries): appearance over the whole gallery R1 22.8 / mAP 20.1; within +-60 s R1 52.1 / mAP 57.7.
    The old road-topology gate (10 of 46 cameras mapped, unsynchronised times) scored R1 0.0; the colour gate (noisy
    colours) and a vehicle-type gate both lowered R1 (52 -> 41 / 50), so the colour gate is off by default and the
    type gate is gone. Footage without a shared clock is not time-filtered. Keeping only the best track per camera
    lowered mAP too (57.7 -> 35.0), so repeated tracks of one vehicle are folded later by the API (src/query/dedup.py).
    """
    from src.index import clock as CK
    db = connect()
    try:
        q = db.execute("SELECT t.*, ch.camera, ch.source as video_source, coalesce(ch.dataset, 'meva') as dataset "
                       "FROM tracks t JOIN chunks ch ON ch.id = t.chunk_id WHERE t.id = ?", (track_row,)).fetchone()
        if not q:
            raise KeyError(f"Vehicle track #{track_row} not found in database.")
        q_start, q_end = float(q["start_s"]), float(q["end_s"])
        q_attrs = json.loads(q["attrs_json"] or "{}")
        q_color = extract_color(q_attrs, q["caption"])
        q_type = extract_type(q_attrs, q["caption"])
        q_clock = CK.clock(q["video_source"], q_start)
        q_iv = (q_clock[0], q_clock[1], q_clock[1] + (q_end - q_start)) if q_clock else None
        timed = use_st_filter and q_iv is not None

        # never match across datasets (separate footage collections)
        sql = ("SELECT t.*, ch.camera, ch.source as video_source, ch.start_s as chunk_start FROM tracks t "
               "JOIN chunks ch ON ch.id = t.chunk_id "
               "WHERE t.kind = 'vehicle' AND t.id != ? AND coalesce(ch.dataset, 'meva') = ?")
        params = [track_row, q["dataset"]]
        if not same_camera:
            sql += " AND ch.camera != ?"
            params.append(q["camera"])
        candidates = []
        for c in db.execute(sql, params).fetchall():
            gap = None
            if q_iv is not None:
                cc = CK.clock(c["video_source"], float(c["start_s"]))
                if cc:
                    gap = CK.gap(q_iv, (cc[0], cc[1], cc[1] + float(c["end_s"]) - float(c["start_s"])))
            if timed and (gap is None or gap > window_s):
                continue
            candidates.append((c, gap))

        vecs = _unit_vectors([track_row] + [c["id"] for c, _ in candidates])
        q_vec = vecs.get(track_row)
        if q_vec is None:
            q_vec = get_track_crop_embedding(q["crops_dir"])

        matches = []
        for c, gap in candidates:
            c_attrs = json.loads(c["attrs_json"] or "{}")
            c_color = extract_color(c_attrs, c["caption"])
            color_match = not (q_color and c_color and q_color != c_color)
            if use_color_gate and not color_match:
                continue
            c_type = extract_type(c_attrs, c["caption"])
            c_vec = vecs.get(c["id"])
            if c_vec is None:
                c_vec = get_track_crop_embedding(c["crops_dir"])
            sim = float(np.dot(q_vec, c_vec)) if q_vec is not None and c_vec is not None else 0.0
            c_start, c_end, chunk_start = float(c["start_s"]), float(c["end_s"]), float(c["chunk_start"])
            t0 = max(0.0, round(c_start - chunk_start, 1))
            t1 = max(t0 + 1.0, round(min(c_end - chunk_start, 10.0), 1))
            matches.append({
                "track_row": c["id"], "camera": c["camera"], "chunk_id": c["chunk_id"],
                "start_s": round(c_start, 1), "end_s": round(c_end, 1),
                "score": round(max(0.0, min(1.0, sim)), 3), "appearance_sim": round(max(0.0, sim), 3),
                "st_valid": gap is not None and gap <= window_s, "time_gap_s": None if gap is None else round(gap, 1),
                "color_match": color_match, "type_match": not (q_type and c_type and q_type != c_type),
                "attrs": c_attrs, "caption": c["caption"], "thumb": f"/api/thumb/{c['id']}",
                "clip": f"/api/clip/{c['chunk_id']}", "clip_t0": t0, "clip_t1": t1,
            })
        matches.sort(key=lambda m: -m["score"])
        has_crops = bool(q["crops_dir"]) and any(Path(q["crops_dir"]).glob("*.jpg"))
        return {
            "query": {
                "track_row": track_row, "camera": q["camera"], "start_s": round(q_start, 1), "end_s": round(q_end, 1),
                "attrs": q_attrs, "color": q_color, "type": q_type, "caption": q["caption"],
                "thumb": f"/api/thumb/{track_row}" if has_crops else None,
                "synchronised_clock": q_iv is not None,
            },
            "k": k, "use_st_filter": use_st_filter, "time_window_s": window_s if timed else None,
            "use_color_gate": use_color_gate,
            "results": matches[:k],
        }
    finally:
        db.close()
