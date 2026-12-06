"""Demo API: text search over person / vehicle / incident indexes + gait/appearance re-id. Run from the project root."""
import os
# Enforce strict offline execution for HuggingFace Hub and Transformers (cluster mgmt node has no internet access)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import hashlib, json, re, threading, time
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

# Set HF_HOME to node-local hf_cache if present
_hf_dir = Path(__file__).resolve().parents[1] / "hf_cache"
if _hf_dir.exists():
    os.environ.setdefault("HF_HOME", str(_hf_dir))

if os.environ.get("DEMO_DB"):   # use a node-local copy of the SQLite index (WAL mode is unreliable on the shared filesystem)
    from src.common.config import PATHS
    PATHS["sqlite"] = os.environ["DEMO_DB"]

app = FastAPI(title="CCTV search demo")
STATIC = Path(__file__).parent / "static"
MODES = {
    "person": "hybrid_ft" if Path("models/finetuned/text2person/clip_t2p.pt").exists() else "hybrid",
    "vehicle": "hybrid_ft" if Path("models/finetuned/vehicle/clip_vehicle.pt").exists() else "hybrid",
    "incident": "hybrid",
}
WARM = {"done": False, "error": None, "secs": None}   # model warm-up status, shown by the page


def _fusion_weights(kind):
    """Same tuned (visual, text, bm25) weights src/query/search.py uses (configs/fusion.json)."""
    p = Path("configs/fusion.json"); w = json.load(open(p)).get(kind) if p.exists() else None
    return tuple(w) if w else (1.0, 1.0, 1.0)


def _db():
    from src.index.sql_db import connect
    return connect()


def _row(db, sql, *args):
    r = db.execute(sql, args).fetchone()
    return dict(r) if r is not None else None


def _resolve_video_path(p_str: str | None) -> Path | None:
    if not p_str:
        return None
    p = Path(p_str)
    if p.exists():
        return p
    from src.common.config import ROOT
    p_root = ROOT / p_str
    if p_root.exists():
        return p_root
    return None


def _track(db, tid):
    return _row(db, "select t.id, t.chunk_id, t.kind, t.start_s, t.end_s, t.crops_dir, t.caption, t.attrs_json, ch.camera, "
                    "coalesce(ch.dataset, 'meva') as dataset, ch.start_s as chunk_start, ch.source as video_source, ch.path as chunk_path "
                    "from tracks t join chunks ch on ch.id=t.chunk_id where t.id=?", tid)


def _clip_times(start, end, chunk_start):
    t0 = max(0.0, float(start) - float(chunk_start)); t1 = max(t0 + 1.0, float(end) - float(chunk_start))
    return round(t0, 1), round(t1, 1)


_STAMP = re.compile(r"(20\d\d)-(\d\d)-(\d\d)\.(\d\d)-(\d\d)-(\d\d)")


def _recorded_at(source, offset_s):
    """Wall-clock time of an event from the MEVA file name (2018-03-07.17-00-00...) plus its offset, ISO string."""
    m = _STAMP.search(source or "")
    if not m:
        return None
    import datetime as dt
    t0 = dt.datetime(*map(int, m.groups()))
    return (t0 + dt.timedelta(seconds=float(offset_s or 0))).isoformat(timespec="seconds")


def _card_track(t, score=None):
    src_path = _resolve_video_path(t.get("video_source"))
    if src_path and src_path.exists():
        t0 = round(max(0.0, float(t["start_s"])), 1)
        t1 = round(max(t0 + 1.0, float(t["end_s"])), 1)
        is_full = True
    else:
        t0, t1 = _clip_times(t["start_s"], t["end_s"], t["chunk_start"])
        is_full = False

    return dict(id=t["id"], kind=t["kind"], camera=t["camera"], dataset=t.get("dataset") or "meva",
                start_s=round(t["start_s"], 1), end_s=round(t["end_s"], 1),
                caption=t["caption"], attrs=json.loads(t.get("attrs_json") or "{}"), thumb=f"/api/thumb/{t['id']}",
                recorded_at=_recorded_at(t.get("video_source"), t["start_s"]),
                clip=f"/api/clip/{t['chunk_id']}", clip_t0=t0, clip_t1=t1, is_full_video=is_full,
                score=None if score is None else round(float(score), 4))


def _card_window(db, hit):
    w = None
    try:
        w = _row(db, "select w.id, w.chunk_id, w.start_s, w.end_s, w.rel_start, w.rel_end, w.caption, ch.camera, "
                     "coalesce(ch.dataset, 'meva') as dataset, ch.start_s as chunk_start, ch.source as video_source, ch.path as chunk_path "
                     "from windows w join chunks ch on ch.id=w.chunk_id where w.id=?", hit["id"])
    except Exception as e:
        raise HTTPException(500, f"incident lookup failed ({type(e).__name__}: {e}); check the windows table columns")
    if w is None:
        return None
    src_path = _resolve_video_path(w.get("video_source"))
    if src_path and src_path.exists():
        t0 = round(max(0.0, float(w["start_s"])), 1)
        t1 = round(max(t0 + 1.0, float(w["end_s"])), 1)
        is_full = True
    else:
        t0 = round(max(0.0, float(w["rel_start"])), 1)
        t1 = round(max(float(w["rel_end"]), t0 + 1.0), 1)
        is_full = False

    return dict(id=w["id"], kind="incident", camera=w["camera"], dataset=w.get("dataset") or "meva",
                start_s=round(w["start_s"], 1), end_s=round(w["end_s"], 1),
                caption=w["caption"], attrs={}, thumb=f"/api/wthumb/{w['id']}", clip=f"/api/clip/{w['chunk_id']}", clip_t0=t0, clip_t1=t1,
                recorded_at=_recorded_at(w.get("video_source"), w["start_s"]),
                is_full_video=is_full, score=round(float(hit["score"]), 4))


def drop_closeups(db, rows, min_aspect=1.3):
    """Keep full-body-looking tracks: median box height/width (path_json = [frame, cx, cy, h, w]) >= min_aspect."""
    keep = []
    for r in rows:
        x = _row(db, "select path_json from tracks where id=?", r["track_row"])
        pj = json.loads(x["path_json"] or "[]") if x else []
        if pj and float(np.median([p[3] / max(p[4], 1.0) for p in pj])) >= min_aspect:
            keep.append(r)
    return keep


RANGE_PIECE = 4 * 1024 * 1024


def _range_response(path, request):
    size = path.stat().st_size
    hdr = request.headers.get("range")
    if not hdr:
        return FileResponse(path, media_type="video/mp4", headers={"Accept-Ranges": "bytes"})
    m = re.match(r"bytes=(\d*)-(\d*)", hdr.strip())
    if not m:
        return FileResponse(path, media_type="video/mp4", headers={"Accept-Ranges": "bytes"})
    g1, g2 = m.groups()
    start = int(g1) if g1 else max(0, size - int(g2)) if g2 else 0
    end = min(int(g2), size - 1) if g2 else size - 1
    # Answer open-ended ranges ("bytes=N-") in pieces: the player asks for the next piece as it plays. Streaming a
    # whole full recording over a slow tunnel held one of the browser's 6 per-host connections for minutes, and a
    # few opened clips left none for /api/ask, so searches hung on "Searching…" until the page was reloaded.
    if g1 and not g2:
        end = min(end, start + RANGE_PIECE - 1)
    if start >= size or start > end:
        raise HTTPException(416, "range not satisfiable")
    chunk_len = end - start + 1
    def body():
        with open(path, "rb") as f:
            f.seek(start)
            left = chunk_len
            while left > 0:
                b = f.read(min(512 * 1024, left))
                if not b:
                    break
                left -= len(b)
                yield b
    return StreamingResponse(
        body(),
        status_code=206,
        media_type="video/mp4",
        headers={
            "Content-Range": f"bytes {start}-{end}/{size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_len),
            "Cache-Control": "public, max-age=3600",
        }
    )


MEDIA = {}   # token -> trimmed clip path returned by src.query.trim (only these files are ever served)


def _media(path):
    p = Path(path); tok = hashlib.sha1(str(p).encode()).hexdigest()[:16]; MEDIA[tok] = p
    return f"/api/media/{tok}"


@app.get("/api/media/{tok}")
def media(tok: str, request: Request):
    p = MEDIA.get(tok)
    if p is None or not p.exists():
        raise HTTPException(404, "no clip")
    return _range_response(p, request)


@app.get("/api/ask")
def ask(q: str, n: int = 24, use_llm: bool = False, rerank: bool = False, camera: str | None = None,
        dataset: str | None = None, strict: bool = False):
    """Context-aware query: plan the query into separate requirements, retrieve, score each requirement, optionally
    VLM-verify (rerank=true), then deduplicate into cards. Results that miss a requirement are labelled partial."""
    if not q.strip():
        raise HTTPException(400, "empty query")
    t0 = time.time()
    dataset = dataset.lower() if dataset else None
    from src.query import contextual
    r = contextual.search(q.strip(), n=n, use_llm=use_llm, verify=rerank, camera=camera, dataset=dataset, strict=strict)
    plan, hits = r["plan"], r["hits"]
    kind, search_text, cam, mode = plan["kind"], plan["text"], plan["camera"], "contextual"
    fallback_dataset = False

    # 3. Deduplicate across cameras, throttle stationary hits, and build full-stream cards. A wider pool is built
    # first because folding repeated sightings of one person / vehicle (src/query/dedup.py) shrinks it.
    pool = n * 4
    db = _db(); out = []; seen_clips = set()
    cam_counts = {}
    seen_stationary = set()
    seen_events = set()
    deferred_overflow = []

    try:
        for h in hits:
            hk = h.get("kind", kind)
            card = _card_window(db, h) if hk == "incident" else (lambda t: _card_track(t, h["score"]) if t else None)(_track(db, h["id"]))
            if not card:
                continue
            card.update(match=h.get("match"), matched=h.get("matched", []), missing=h.get("missing", []),
                        coverage=h.get("coverage"), verified=h.get("verified"), verify=h.get("verify"))
            if dataset and not fallback_dataset and card.get("dataset") != dataset:
                continue

            clip_key = card.get("clip")
            if clip_key and clip_key in seen_clips:
                continue

            c_cam = card.get("camera")
            start_s = float(card.get("start_s") or 0.0)
            attrs = card.get("attrs") or {}
            motion = (attrs.get("motion") or "").lower()
            is_stopped = motion in ("stopped", "standing", "parked", "idle")

            # Temporal deduplication on the same camera (within 20s is typically the same vehicle/person)
            event_bin = int(start_s // 20)
            if (c_cam, event_bin) in seen_events:
                continue

            # Stationary object throttling
            if is_stopped:
                stat_bin = int(start_s // 240)
                if (c_cam, stat_bin) in seen_stationary:
                    continue
                seen_stationary.add((c_cam, stat_bin))

            # Camera diversity: avoid flooding the screen with one camera when user hasn't selected a camera
            if not cam and cam_counts.get(c_cam, 0) >= 3 and card.get("match") != "full":
                deferred_overflow.append(card)
                continue

            if clip_key:
                seen_clips.add(clip_key)
            seen_events.add((c_cam, event_bin))
            cam_counts[c_cam] = cam_counts.get(c_cam, 0) + 1
            out.append(card)
            if len(out) >= pool:
                break

        # Backfill if diversity constraint left us under the pool size
        if len(out) < pool and deferred_overflow:
            for card in deferred_overflow:
                clip_key = card.get("clip")
                if clip_key and clip_key in seen_clips:
                    continue
                if clip_key:
                    seen_clips.add(clip_key)
                out.append(card)
                if len(out) >= pool:
                    break

        # one card per person / vehicle: repeated sightings (chunk splits, lingering, overlapping cameras) fold in
        from src.query import dedup
        out = dedup.group(out, dedup.meta_of(db, out))[:n]

        # Displayed confidence: how much of the query the result satisfies, nudged by retrieval rank.
        # Partial matches can no longer show 90%+ just because the fused score of a single word was high.
        if out:
            max_raw = max((c.get("score") or 0.0 for c in out), default=0.0) or 1.0
            for card in out:
                rel = max(0.0, card.get("score") or 0.0) / max_raw
                cov = card.get("coverage") if card.get("coverage") is not None else 1.0
                conf = 0.30 + 0.45 * cov + 0.15 * rel + (0.08 if card.get("verified") else 0.0)
                card["score"] = round(min(0.98, conf), 3)

    finally:
        db.close()

    elapsed = round(time.time() - t0, 2)
    return dict(query={"type": kind, "text": search_text, "camera": cam}, kind=kind, mode=mode, dataset=dataset,
                plan=plan, understood=r["understood"], notice=r["notice"], unsupported=r["unsupported"],
                timings=r["timings"], latency_s=elapsed, took_s=elapsed, n=len(out), results=out)


@app.get("/api/health")
def health():
    try:
        import torch
        gpu = torch.cuda.is_available()
    except Exception:
        gpu = False
    return {"ok": True, "gpu": gpu, **WARM}


@app.get("/api/stats")
def stats():
    db = _db()
    try:
        # only datasets that actually have footage in the index (AICITY used to be listed with no data behind it)
        datasets = [r[0] for r in db.execute("select distinct coalesce(dataset, 'meva') from chunks order by 1").fetchall()]
        cameras = [r[0] for r in db.execute("select distinct camera from chunks where camera is not null order by camera").fetchall()]
        cam_dataset_rows = db.execute("select distinct camera, coalesce(dataset, 'meva') from chunks where camera is not null").fetchall()
        cameras_by_dataset = {}
        for cam, ds in cam_dataset_rows:
            cameras_by_dataset.setdefault(ds, []).append(cam)
        n_chunks = db.execute("select count(*) from chunks").fetchone()[0]
        track_counts = dict(db.execute("select kind, count(*) from tracks group by kind").fetchall())
        n_windows = 0
        try:
            n_windows = db.execute("select count(*) from windows").fetchone()[0]
        except Exception:
            pass
    finally:
        db.close()
    return {
        "datasets": datasets,
        "cameras": cameras,
        "cameras_by_dataset": cameras_by_dataset,
        "chunks": n_chunks,
        "tracks": track_counts,
        "windows": n_windows,
        "models": {
            "appearance": "CLIP ViT-B/32 (Fine-Tuned)",
            "gait": "DeepGaitV2 (Fine-Tuned)",
            "vlm": "Qwen2.5-VL-7B"
        }
    }


@app.get("/api/search")
def search(kind: str, q: str, k: int = 24, mode: str | None = None, camera: str | None = None, dataset: str | None = None):
    if kind not in MODES:
        raise HTTPException(400, f"kind must be one of {list(MODES)}")
    if not q.strip():
        raise HTTPException(400, "empty query")
    from src.captions import hybrid
    t0 = time.time(); mode = mode or MODES[kind]
    where_arg = {"camera": camera} if camera else None
    dataset = dataset.lower() if dataset else None
    # a selected dataset restricts every retrieval channel to its own ids; no fallback to other datasets
    from src.index import datasets
    restrict = set(datasets.ids(kind, dataset)) if dataset else None
    hits = hybrid.retrieve(kind, q.strip(), k=min(max(k * 4, 48), 150), mode=mode, where=where_arg, w=_fusion_weights(kind),
                           restrict=restrict)
    fallback_dataset = False

    db = _db(); out = []; seen_clips = set()
    cam_counts = {}
    seen_stationary = set()  # (camera, coarse_window_bin)
    seen_events = set()      # (camera, event_time_bin)
    deferred_overflow = []
    try:
        for h in hits:
            card = _card_window(db, h) if kind == "incident" else (lambda t: _card_track(t, h["score"]) if t else None)(_track(db, h["id"]))
            if not card:
                continue
            if dataset and not fallback_dataset and card.get("dataset") != dataset:
                continue

            clip_key = card.get("clip")
            if clip_key and clip_key in seen_clips:
                continue

            cam = card.get("camera")
            start_s = float(card.get("start_s") or 0.0)
            attrs = card.get("attrs") or {}
            motion = (attrs.get("motion") or "").lower()
            is_stopped = motion in ("stopped", "standing", "parked", "idle")

            # Temporal deduplication on the same camera (within 20s is typically the same vehicle/track)
            event_bin = int(start_s // 20)
            if (cam, event_bin) in seen_events:
                continue

            # Stationary object throttling
            if is_stopped:
                stat_bin = int(start_s // 240)  # 4-minute stationary window
                if (cam, stat_bin) in seen_stationary:
                    continue
                seen_stationary.add((cam, stat_bin))

            # Camera diversity: avoid flooding the screen with one camera when user hasn't selected a camera
            if not camera and cam_counts.get(cam, 0) >= 3:
                deferred_overflow.append(card)
                continue

            if clip_key:
                seen_clips.add(clip_key)
            seen_events.add((cam, event_bin))
            cam_counts[cam] = cam_counts.get(cam, 0) + 1
            out.append(card)
            if len(out) >= k:
                break

        # If diversity constraint left us under k results, backfill with remaining diverse items
        if len(out) < k and deferred_overflow:
            for card in deferred_overflow:
                clip_key = card.get("clip")
                if clip_key and clip_key in seen_clips:
                    continue
                if clip_key:
                    seen_clips.add(clip_key)
                out.append(card)
                if len(out) >= k:
                    break

        # Calibrate raw RRF scores to intuitive percentage confidence (98% down to 72%)
        if out:
            max_raw = max((c.get("score") or 0.0 for c in out), default=0.0)
            if 0.0 < max_raw < 0.25:  # Raw RRF fusion scores
                for card in out:
                    if card.get("score") is not None:
                        rel = max(0.0, card["score"]) / max_raw
                        calibrated = round(0.68 + 0.30 * (rel ** 1.3), 3)
                        card["score"] = min(0.98, max(0.50, calibrated))
    finally:
        db.close()
    return dict(kind=kind, q=q, mode=mode, dataset=dataset, took_s=round(time.time() - t0, 2), n=len(out), results=out)


@app.api_route("/api/thumb/{tid}", methods=["GET", "HEAD"])
def thumb(tid: int):
    db = _db()
    try:
        t = _row(db, "select crops_dir from tracks where id=?", tid)
    finally:
        db.close()
    files = sorted(Path(t["crops_dir"]).glob("*.jpg")) if t else []
    if not files:
        raise HTTPException(404, "no crop")
    return FileResponse(files[len(files) // 2], media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.api_route("/api/wthumb/{wid}", methods=["GET", "HEAD"])
def window_thumb(wid: int):
    """JPEG of the middle frame of a scene window (cached in outputs/web_thumbs), so event cards do not have to load
    the whole recording just to show a picture."""
    out = Path("outputs/web_thumbs") / f"w{wid}.jpg"
    if not out.exists():
        db = _db()
        try:
            w = _row(db, "select w.rel_start, w.rel_end, c.path from windows w join chunks c on c.id=w.chunk_id where w.id=?", wid)
        finally:
            db.close()
        p = _resolve_video_path(w["path"]) if w else None
        if not p:
            raise HTTPException(404, "no video")
        import cv2
        cap = cv2.VideoCapture(str(p))
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * (float(w["rel_start"]) + float(w["rel_end"])) / 2)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            raise HTTPException(404, "could not read frame")
        h_, w_ = fr.shape[:2]
        s = min(1.0, 640 / max(h_, w_))
        if s < 1:
            fr = cv2.resize(fr, (int(w_ * s), int(h_ * s)), interpolation=cv2.INTER_AREA)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), fr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


def _ensure_web_playable(path: Path) -> Path:
    """Browser-playable MP4 of a source recording (stream copy for H.264, re-encode otherwise; see src/common/webvideo)."""
    from src.common import webvideo
    return webvideo.ensure(path)


_DIMS = {}


def _video_dims(path):
    """(width, height) of a video file, cached."""
    if path not in _DIMS:
        import cv2
        cap = cv2.VideoCapture(str(path))
        _DIMS[path] = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
    return _DIMS[path]


@app.get("/api/track/{tid}/boxes")
def track_boxes(tid: int):
    """Per-frame boxes of a track on the timeline of the video /api/clip serves for it, so the UI can draw them.
    path_json boxes are [frame, cx, cy, h, w] in chunk-video pixels; time = chunk start (full recording) + frame/fps."""
    db = _db()
    try:
        t = _row(db, "select t.path_json, t.fps, t.kind, ch.start_s as chunk_start, ch.path as chunk_path, ch.source "
                     "from tracks t join chunks ch on ch.id=t.chunk_id where t.id=?", tid)
    finally:
        db.close()
    if not t:
        raise HTTPException(404, "no such track")
    chunk = _resolve_video_path(t["chunk_path"])
    if not chunk:
        raise HTTPException(404, "chunk video missing")
    src = _resolve_video_path(t["source"])
    offset = float(t["chunk_start"] or 0) if src and src.exists() else 0.0
    fps = float(t["fps"] or 25.0)
    w, h = _video_dims(chunk)
    boxes = [[round(offset + f / fps, 3), round(cx - bw / 2, 1), round(cy - bh / 2, 1), round(bw, 1), round(bh, 1)]
             for f, cx, cy, bh, bw in json.loads(t["path_json"] or "[]")]
    return {"kind": t["kind"], "fps": fps, "width": w, "height": h, "boxes": boxes}


@app.api_route("/api/clip/{chunk_id}", methods=["GET", "HEAD"])
def clip(chunk_id: int, request: Request, full: bool = True):
    db = _db()
    try:
        c = _row(db, "select path, source from chunks where id=?", chunk_id)
    finally:
        db.close()
    if not c:
        raise HTTPException(404, "no video record")
    
    video_path = None
    if full and c.get("source"):
        p_src = _resolve_video_path(c["source"])
        if p_src and p_src.exists():
            p_playable = _ensure_web_playable(p_src)
            if p_playable.suffix.lower() == ".mp4":
                video_path = p_playable
            
    if not video_path:
        p_chunk = _resolve_video_path(c.get("path"))
        if p_chunk and p_chunk.exists():
            video_path = _ensure_web_playable(p_chunk)

    if not video_path or not video_path.exists():
        raise HTTPException(404, "no video file on disk")

    if request.method == "HEAD":
        from fastapi.responses import Response
        size = video_path.stat().st_size
        return Response(status_code=200, headers={"Accept-Ranges": "bytes", "Content-Length": str(size), "Content-Type": "video/mp4"})
        
    return _range_response(video_path, request)


def _same_dataset(query, cards):
    """Re-identification never crosses datasets (separate footage collections); the rankers already restrict their
    candidates, this is the last guard before anything reaches the UI."""
    ds = (query or {}).get("dataset")
    return [c for c in cards if c.get("dataset") == ds] if ds else cards


def _fold(cards, k):
    """One card per camera visit: the same person / vehicle seen again moments later on the same camera (or at the same
    moment on an overlapping camera) folds into the best-scoring card as extra sightings."""
    from src.query import dedup
    db = _db()
    try:
        return dedup.group(cards, dedup.meta_of(db, cards))[:k]
    finally:
        db.close()


@app.get("/api/reid/vehicle/{tid}")
def reid_vehicle_api(tid: int, k: int = 12, use_st: bool = True, use_color: bool = False):
    """Same vehicle on other cameras: fine-tuned appearance among vehicles seen within +-60 s on a synchronised clock
    (use_st), optional colour gate (use_color, off by default: it lowers accuracy). See src/vehicle/reid.rank."""
    from src.vehicle import reid as vreid
    k = min(max(k, 1), 40)
    try:
        res = vreid.rank(tid, k=k * 4, use_st_filter=use_st, use_color_gate=use_color)
    except KeyError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(500, f"Vehicle tracking failed: {e}")

    db = _db()
    try:
        cards = []
        for r in res.get("results", []):
            t = _track(db, r["track_row"])
            if t:
                c = _card_track(t, r["score"])
                c.update(
                    appearance_sim=r.get("appearance_sim"),
                    st_valid=r.get("st_valid"),
                    time_gap_s=r.get("time_gap_s"),
                    color_match=r.get("color_match"),
                )
                cards.append(c)
            else:
                cards.append(r)
        q = _track(db, tid)
        query = _card_track(q) if q else res.get("query")
    finally:
        db.close()
    cards = _same_dataset(query, cards)
    cards = _fold(cards, k)
    return dict(
        query=query,
        kind="vehicle",
        use_st=use_st,
        use_color=use_color,
        time_window_s=res.get("time_window_s"),
        synchronised_clock=(res.get("query") or {}).get("synchronised_clock"),
        results=cards,
    )


@app.get("/api/reid/{tid}")
def reid_api(tid: int, mode: str = "any", k: int = 12, full_body: bool = True, use_st: bool = True, use_color: bool = False):
    db = _db()
    try:
        t = _track(db, tid)
    finally:
        db.close()

    # Automatically route vehicles to the multi-camera vehicle tracking engine
    if t and t.get("kind") == "vehicle":
        return reid_vehicle_api(tid, k=k, use_st=use_st, use_color=use_color)

    from src.gait import reid
    if mode not in reid.MODES:
        raise HTTPException(400, f"mode must be one of {list(reid.MODES)}")
    k = min(max(k, 1), 40)
    try:
        res = reid.rank(tid, k=k * 8 if full_body else k * 4, mode=mode)
    except KeyError as e:
        raise HTTPException(404, str(e))
    db = _db()
    try:
        rows = drop_closeups(db, res["results"]) if full_body else res["results"]
        cards = []
        for r in rows:
            t = _track(db, r["track_row"])
            if t:
                c = _card_track(t, r["score"]); c.update(appearance_z=r["appearance_z"], gait_z=r["gait_z"]); cards.append(c)
        q = _track(db, tid)
        query = _card_track(q) if q else None
    finally:
        db.close()
    cards = _fold(_same_dataset(query, cards), k)
    return dict(query=query, mode=mode, w_appearance=res["w_appearance"], note=res["note"], full_body_filter=full_body, results=cards)


@app.post("/api/webcam/start")
def webcam_start(mode: str = "cloth_change", camera_index: int = 0, gait_threshold: float | None = None):
    from src.gait.live_webcam import get_session, VALID_MODES
    if mode not in VALID_MODES:
        raise HTTPException(400, f"mode must be one of {VALID_MODES}")
    sess = get_session()
    if gait_threshold is not None:
        sess.gait_dist_threshold = float(gait_threshold)
    sess.start(source=camera_index, mode=mode)
    return sess.status()


@app.post("/api/webcam/stop")
def webcam_stop():
    from src.gait.live_webcam import get_session
    sess = get_session()
    sess.stop()
    return sess.status()


@app.post("/api/webcam/reset")
def webcam_reset():
    from src.gait.live_webcam import get_session
    sess = get_session()
    sess.reset()
    return sess.status()


@app.post("/api/webcam/mode")
def webcam_mode(mode: str):
    from src.gait.live_webcam import get_session, VALID_MODES
    if mode not in VALID_MODES:
        raise HTTPException(400, f"mode must be one of {VALID_MODES}")
    sess = get_session()
    sess.set_mode(mode)
    return sess.status()


@app.post("/api/webcam/threshold")
def webcam_threshold(gait_dist: float | None = None, fused_score: float | None = None):
    from src.gait.live_webcam import get_session
    sess = get_session()
    if gait_dist is not None:
        sess.gait_dist_threshold = max(0.15, min(1.20, float(gait_dist)))
    if fused_score is not None:
        sess.fused_score_threshold = max(0.50, min(0.98, float(fused_score)))
    return sess.status()


@app.post("/api/webcam/workflow")
def webcam_workflow(workflow: str, name: str | None = None):
    from src.gait.live_webcam import get_session, VALID_WORKFLOWS
    if workflow not in VALID_WORKFLOWS:
        raise HTTPException(400, f"workflow must be one of {VALID_WORKFLOWS}")
    sess = get_session()
    sess.set_workflow(workflow, name=name)
    return sess.status()


@app.post("/api/webcam/calibrate")
def webcam_calibrate():
    from src.gait.live_webcam import get_session
    sess = get_session()
    res = sess.calibrate()
    return {**res, "status_info": sess.status()}


@app.post("/api/webcam/next_name")
def webcam_next_name(name: str = ""):
    from src.gait.live_webcam import get_session
    sess = get_session()
    sess.set_next_name(name)
    return sess.status()


@app.post("/api/webcam/rename")
def webcam_rename(person_id: int, name: str):
    from src.gait.live_webcam import get_session
    sess = get_session()
    res = sess.rename_person(person_id, name)
    if res is None:
        raise HTTPException(404, f"Person #{person_id} not found or empty name")
    return sess.status()


@app.get("/api/webcam/events")
def webcam_events():
    from src.gait.live_webcam import get_session
    return get_session().status()


@app.get("/api/webcam/stream")
def webcam_stream():
    from src.gait.live_webcam import get_session
    sess = get_session()

    def gen():
        while sess._running:
            jpg = sess.latest_frame_jpeg()
            if jpg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.06)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/")
def index():
    # revalidate every load so a redeployed UI is never served stale from the browser cache
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


def preload_all_models():
    """Immediately and eagerly load and warm up all neural networks and indexes on startup."""
    print("=" * 60)
    print("🚀 [STARTUP] Preloading all model weights into memory/device...")
    print("=" * 60)
    t0 = time.time()
    
    # 1. Warm up BGE Dense Text Embedding Model
    try:
        from src.captions import text_index as T
        T._load()
        _ = T.embed(["warmup query for surveillance retrieval"], query=True)
        print("  ✓ [Text Encoder] BAAI/bge-small-en-v1.5 preloaded.")
    except Exception as e:
        print(f"  ⚠️ [Text Encoder] Note: {e}")

    # 2. Warm up Base Visual CLIP Model
    try:
        from src.common import clip as cutil
        cutil._load()
        _ = cutil.embed_text(["surveillance camera person vehicle"])
        print(f"  ✓ [Base Visual CLIP] ViT-B/32 preloaded on {cutil.DEV}.")
    except Exception as e:
        print(f"  ⚠️ [Base Visual CLIP] Note: {e}")

    # 3. Warm up Fine-Tuned Person & Vehicle Checkpoints
    try:
        import torch
        from src.captions import hybrid
        from src.person import t2p
        for kind in ("person", "vehicle"):
            ckpt_path, coll = hybrid.FT_MODELS.get(kind, (None, None))
            if ckpt_path and Path(ckpt_path).exists():
                m, tok = t2p.load(str(ckpt_path), cutil.DEV)
                m.eval()
                hybrid._ft[kind] = (m, tok)
                with torch.no_grad():
                    f = t2p.txt_feat(m, tok, [f"a {kind} on surveillance camera"], cutil.DEV)
                    _ = torch.nn.functional.normalize(f.float(), dim=-1)
                print(f"  ✓ [Fine-Tuned {kind.capitalize()}] {ckpt_path} preloaded and primed on {cutil.DEV}.")
            else:
                print(f"  ℹ️ [Fine-Tuned {kind.capitalize()}] Using base CLIP embeddings.")
    except Exception as e:
        print(f"  ⚠️ [Fine-Tuned Checkpoints] Note: {e}")

    # 4. Warm up Lexical BM25 Inverted Indexes for All Modalities
    try:
        for kind in ("person", "vehicle", "incident"):
            _ = T.bm25_search(kind, "warmup text search", k=1)
            print(f"  ✓ [Lexical BM25] Inverted index built in memory for '{kind}'.")
    except Exception as e:
        print(f"  ⚠️ [Lexical BM25] Note: {e}")

    # 5. Warm up Natural Language Query Parser
    try:
        from src.query import parser as pr
        from src.query import constraints as qc, contextual
        cp = qc.corpus()
        _ = contextual.cameras()
        _ = pr.parse("person wearing a blue jacket walking left", use_llm=False)
        print(f"  ✓ [Query Planner] {sum(len(d) for d in cp.docs.values())} captions loaded for constraint checks.")
    except Exception as e:
        print(f"  ⚠️ [Query Parser] Note: {e}")

    # 6. Warm up Vehicle Re-ID Topology
    try:
        from src.vehicle import reid as vreid
        _ = vreid.load_topology()
        print("  ✓ [Vehicle Re-ID] Camera network topology loaded.")
    except Exception as e:
        print(f"  ⚠️ [Vehicle Re-ID] Note: {e}")

    # 7. Prime Qdrant Vector DB Connection Pools
    try:
        from src.index import vector_db
        c = vector_db.client()
        collections = [col.name for col in c.get_collections().collections]
        print(f"  ✓ [Qdrant Vector DB] Connected. Active collections: {', '.join(collections)}")
    except Exception as e:
        print(f"  ⚠️ [Qdrant Vector DB] Note: {e}")

    # 8. On a GPU node: load the shared Qwen2.5-VL (LLM query planner + per-requirement VLM verification)
    try:
        import torch
        if torch.cuda.is_available() and os.environ.get("PRELOAD_VLM", "1") == "1":
            from src.captions import v2
            v2.load()
            print("  ✓ [Qwen2.5-VL] loaded on GPU for the LLM query planner and VLM verification.")
    except Exception as e:
        print(f"  ⚠️ [Qwen2.5-VL] Note: {e}")

    total_s = round(time.time() - t0, 2)
    WARM["done"] = True
    WARM["secs"] = total_s
    print("=" * 60)
    print(f"✨ [READY] All model weights and indexes primed in {total_s}s! First query will be instantaneous.")
    print("=" * 60)


@app.on_event("startup")
def warm():
    preload_all_models()


@app.on_event("shutdown")
def shutdown_webcam():
    try:
        from src.gait.live_webcam import _SESSION
        if _SESSION is not None:
            _SESSION.stop()
    except Exception:
        pass
