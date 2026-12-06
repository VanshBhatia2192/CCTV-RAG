"""Demo API: natural-language search over the person / vehicle / incident indexes, cross-camera re-identification
and the live webcam gait demo. Run from the project root."""
import os

# the cluster nodes have no internet access: load every Hugging Face model from the local cache
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false")

import datetime as dt, json, re, time
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse

_hf_dir = Path(__file__).resolve().parents[1] / "hf_cache"
if _hf_dir.exists():
    os.environ.setdefault("HF_HOME", str(_hf_dir))

if os.environ.get("DEMO_DB"):   # node-local copy of the SQLite index (WAL mode is unreliable on the shared filesystem)
    from src.common.config import PATHS
    PATHS["sqlite"] = os.environ["DEMO_DB"]

app = FastAPI(title="CCTV search demo")
STATIC = Path(__file__).parent / "static"
KINDS = ("person", "vehicle", "incident")
STOPPED = ("stopped", "standing", "parked", "idle")
WARM = {"done": False, "error": None, "secs": None}   # model warm-up status, shown by the page


def _db():
    from src.index.sql_db import connect
    return connect()


def _row(db, sql, *args):
    r = db.execute(sql, args).fetchone()
    return dict(r) if r is not None else None


def _one(sql, *args):
    """_row on a short-lived connection."""
    db = _db()
    try:
        return _row(db, sql, *args)
    finally:
        db.close()


def _resolve_video_path(p_str):
    """Path of a video on disk (as stored, or relative to the project root), or None if it is missing."""
    if not p_str:
        return None
    from src.common.config import ROOT
    for p in (Path(p_str), ROOT / p_str):
        if p.exists():
            return p
    return None


def _track(db, tid):
    return _row(db, "select t.id, t.chunk_id, t.kind, t.start_s, t.end_s, t.crops_dir, t.caption, t.attrs_json, ch.camera, "
                    "coalesce(ch.dataset, 'meva') as dataset, ch.start_s as chunk_start, ch.source as video_source, ch.path as chunk_path "
                    "from tracks t join chunks ch on ch.id=t.chunk_id where t.id=?", tid)


# Result cards

_STAMP = re.compile(r"(20\d\d)-(\d\d)-(\d\d)\.(\d\d)-(\d\d)-(\d\d)")


def _recorded_at(source, offset_s):
    """Wall-clock time of an event from the MEVA file name (2018-03-07.17-00-00...) plus its offset, ISO string."""
    m = _STAMP.search(source or "")
    if not m:
        return None
    t0 = dt.datetime(*map(int, m.groups()))
    return (t0 + dt.timedelta(seconds=float(offset_s or 0))).isoformat(timespec="seconds")


def _span(a, b):
    """(start, end) in seconds, at least one second long."""
    t0 = max(0.0, float(a))
    return round(t0, 1), round(max(t0 + 1.0, float(b)), 1)


def _card(row, kind, thumb, attrs, score, rel_start, rel_end):
    """One search / re-ID result. The clip plays the full recording when it is on disk, otherwise the 10 s chunk."""
    full = _resolve_video_path(row.get("video_source")) is not None
    t0, t1 = _span(row["start_s"], row["end_s"]) if full else _span(rel_start, rel_end)
    return dict(id=row["id"], kind=kind, camera=row["camera"], dataset=row.get("dataset") or "meva",
                start_s=round(row["start_s"], 1), end_s=round(row["end_s"], 1), caption=row["caption"], attrs=attrs,
                thumb=thumb, recorded_at=_recorded_at(row.get("video_source"), row["start_s"]),
                clip=f"/api/clip/{row['chunk_id']}", clip_t0=t0, clip_t1=t1, is_full_video=full,
                score=None if score is None else round(float(score), 4))


def _card_track(t, score=None):
    return _card(t, t["kind"], f"/api/thumb/{t['id']}", json.loads(t.get("attrs_json") or "{}"), score,
                 float(t["start_s"]) - float(t["chunk_start"]), float(t["end_s"]) - float(t["chunk_start"]))


def _card_window(db, hit):
    try:
        w = _row(db, "select w.id, w.chunk_id, w.start_s, w.end_s, w.rel_start, w.rel_end, w.caption, ch.camera, "
                     "coalesce(ch.dataset, 'meva') as dataset, ch.start_s as chunk_start, ch.source as video_source, ch.path as chunk_path "
                     "from windows w join chunks ch on ch.id=w.chunk_id where w.id=?", hit["id"])
    except Exception as e:
        raise HTTPException(500, f"incident lookup failed ({type(e).__name__}: {e}); check the windows table columns")
    if w is None:
        return None
    return _card(w, "incident", f"/api/wthumb/{w['id']}", {}, hit["score"], w["rel_start"], w["rel_end"])


def _hit_card(db, hit, kind):
    if kind == "incident":
        return _card_window(db, hit)
    t = _track(db, hit["id"])
    return _card_track(t, hit["score"]) if t else None


def _spread(cards, limit, camera_selected, exempt=lambda card: False):
    """Drop repeats and spread results over cameras: one card per clip, one per camera per 20 s, one card of a
    stationary object per camera per 4 min, and at most 3 per camera unless a camera is selected (or exempt(card)).
    Cards held back by the per-camera cap fill any places left at the end."""
    out, overflow, per_cam = [], [], {}
    seen_clips, seen_events, seen_stopped = set(), set(), set()
    for card in cards:
        clip, cam = card.get("clip"), card.get("camera")
        if clip and clip in seen_clips:
            continue
        start = float(card.get("start_s") or 0.0)
        event = (cam, int(start // 20))
        if event in seen_events:
            continue
        if ((card.get("attrs") or {}).get("motion") or "").lower() in STOPPED:
            stopped = (cam, int(start // 240))
            if stopped in seen_stopped:
                continue
            seen_stopped.add(stopped)
        if not camera_selected and per_cam.get(cam, 0) >= 3 and not exempt(card):
            overflow.append(card)
            continue
        if clip:
            seen_clips.add(clip)
        seen_events.add(event)
        per_cam[cam] = per_cam.get(cam, 0) + 1
        out.append(card)
        if len(out) >= limit:
            return out
    for card in overflow:
        if len(out) >= limit:
            break
        clip = card.get("clip")
        if clip and clip in seen_clips:
            continue
        if clip:
            seen_clips.add(clip)
        out.append(card)
    return out


def _fold(db, cards, k):
    """One card per person / vehicle: repeated sightings (chunk splits, lingering, overlapping cameras) fold into the
    best-scoring card (src/query/dedup.py)."""
    from src.query import dedup
    return dedup.group(cards, dedup.meta_of(db, cards))[:k]


def _same_dataset(query, cards):
    """Re-identification never crosses datasets. The rankers already restrict their candidates; this is the last
    guard before anything reaches the UI."""
    ds = (query or {}).get("dataset")
    return [c for c in cards if c.get("dataset") == ds] if ds else cards


# Search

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
    plan = r["plan"]

    def cards(db):
        for h in r["hits"]:
            card = _hit_card(db, h, h.get("kind", plan["kind"]))
            if card and (not dataset or card["dataset"] == dataset):
                card.update(match=h.get("match"), matched=h.get("matched", []), missing=h.get("missing", []),
                            coverage=h.get("coverage"), verified=h.get("verified"), verify=h.get("verify"))
                yield card

    db = _db()
    try:
        # a wider pool first, because folding repeated sightings of one person / vehicle shrinks it
        out = _spread(cards(db), n * 4, plan["camera"], exempt=lambda c: c.get("match") == "full")
        out = _fold(db, out, n)
    finally:
        db.close()

    # displayed confidence: how much of the query the result satisfies, nudged by retrieval rank and VLM verification
    max_raw = max((c.get("score") or 0.0 for c in out), default=0.0) or 1.0
    for card in out:
        rel = max(0.0, card.get("score") or 0.0) / max_raw
        cov = card["coverage"] if card.get("coverage") is not None else 1.0
        card["score"] = round(min(0.98, 0.30 + 0.45 * cov + 0.15 * rel + (0.08 if card.get("verified") else 0.0)), 3)

    elapsed = round(time.time() - t0, 2)
    return dict(query={"type": plan["kind"], "text": plan["text"], "camera": plan["camera"]}, kind=plan["kind"],
                mode="contextual", dataset=dataset, plan=plan, understood=r["understood"], notice=r["notice"],
                unsupported=r["unsupported"], timings=r["timings"], latency_s=elapsed, took_s=elapsed, n=len(out),
                results=out)


@app.get("/api/search")
def search(kind: str, q: str, k: int = 24, mode: str | None = None, camera: str | None = None, dataset: str | None = None):
    """Plain hybrid retrieval for one kind, without query planning."""
    if kind not in KINDS:
        raise HTTPException(400, f"kind must be one of {list(KINDS)}")
    if not q.strip():
        raise HTTPException(400, "empty query")
    from src.captions import hybrid
    from src.index import datasets
    t0 = time.time()
    mode = mode or hybrid.mode_for(kind)
    dataset = dataset.lower() if dataset else None
    # a selected dataset restricts every retrieval channel to its own ids; no fallback to other datasets
    restrict = set(datasets.ids(kind, dataset)) if dataset else None
    hits = hybrid.retrieve(kind, q.strip(), k=min(max(k * 4, 48), 150), mode=mode,
                           where={"camera": camera} if camera else None, w=hybrid.fusion_weights(kind), restrict=restrict)
    db = _db()
    try:
        cards = (c for c in (_hit_card(db, h, kind) for h in hits) if c and (not dataset or c["dataset"] == dataset))
        out = _spread(cards, k, camera)
    finally:
        db.close()

    # raw RRF scores (all below 0.25) are shown as a relative confidence between 68% and 98%
    max_raw = max((c.get("score") or 0.0 for c in out), default=0.0)
    if 0.0 < max_raw < 0.25:
        for card in out:
            if card.get("score") is not None:
                rel = max(0.0, card["score"]) / max_raw
                card["score"] = min(0.98, max(0.50, round(0.68 + 0.30 * rel ** 1.3, 3)))
    return dict(kind=kind, q=q, mode=mode, dataset=dataset, took_s=round(time.time() - t0, 2), n=len(out), results=out)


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
        rows = lambda sql: db.execute(sql).fetchall()
        # only datasets that actually have footage in the index
        datasets = [r[0] for r in rows("select distinct coalesce(dataset, 'meva') from chunks order by 1")]
        cameras = [r[0] for r in rows("select distinct camera from chunks where camera is not null order by camera")]
        cameras_by_dataset = {}
        for cam, ds in rows("select distinct camera, coalesce(dataset, 'meva') from chunks where camera is not null"):
            cameras_by_dataset.setdefault(ds, []).append(cam)
        n_chunks = rows("select count(*) from chunks")[0][0]
        track_counts = dict(rows("select kind, count(*) from tracks group by kind"))
        try:
            n_windows = rows("select count(*) from windows")[0][0]
        except Exception:
            n_windows = 0
    finally:
        db.close()
    return {"datasets": datasets, "cameras": cameras, "cameras_by_dataset": cameras_by_dataset, "chunks": n_chunks,
            "tracks": track_counts, "windows": n_windows,
            "models": {"appearance": "CLIP ViT-B/32 (Fine-Tuned)", "gait": "DeepGaitV2 (Fine-Tuned)", "vlm": "Qwen2.5-VL-7B"}}


# Thumbnails, boxes and video

JPEG_CACHE = {"Cache-Control": "max-age=86400"}


@app.api_route("/api/thumb/{tid}", methods=["GET", "HEAD"])
def thumb(tid: int):
    t = _one("select crops_dir from tracks where id=?", tid)
    files = sorted(Path(t["crops_dir"]).glob("*.jpg")) if t else []
    if not files:
        raise HTTPException(404, "no crop")
    return FileResponse(files[len(files) // 2], media_type="image/jpeg", headers=JPEG_CACHE)


@app.api_route("/api/wthumb/{wid}", methods=["GET", "HEAD"])
def window_thumb(wid: int):
    """JPEG of the middle frame of a scene window (cached in outputs/web_thumbs), so event cards do not have to load
    the whole recording just to show a picture."""
    out = Path("outputs/web_thumbs") / f"w{wid}.jpg"
    if not out.exists():
        w = _one("select w.rel_start, w.rel_end, c.path from windows w join chunks c on c.id=w.chunk_id where w.id=?", wid)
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
        s = min(1.0, 640 / max(fr.shape[:2]))
        if s < 1:
            fr = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)), interpolation=cv2.INTER_AREA)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), fr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return FileResponse(out, media_type="image/jpeg", headers=JPEG_CACHE)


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
    t = _one("select t.path_json, t.fps, t.kind, ch.start_s as chunk_start, ch.path as chunk_path, ch.source "
             "from tracks t join chunks ch on ch.id=t.chunk_id where t.id=?", tid)
    if not t:
        raise HTTPException(404, "no such track")
    chunk = _resolve_video_path(t["chunk_path"])
    if not chunk:
        raise HTTPException(404, "chunk video missing")
    offset = float(t["chunk_start"] or 0) if _resolve_video_path(t["source"]) else 0.0
    fps = float(t["fps"] or 25.0)
    w, h = _video_dims(chunk)
    boxes = [[round(offset + f / fps, 3), round(cx - bw / 2, 1), round(cy - bh / 2, 1), round(bw, 1), round(bh, 1)]
             for f, cx, cy, bh, bw in json.loads(t["path_json"] or "[]")]
    return {"kind": t["kind"], "fps": fps, "width": w, "height": h, "boxes": boxes}


RANGE_PIECE = 4 * 1024 * 1024


def _range_response(path, request):
    """Serve an MP4 with HTTP range requests (206 Partial Content) so the browser can seek."""
    size = path.stat().st_size
    m = re.match(r"bytes=(\d*)-(\d*)", (request.headers.get("range") or "").strip())
    if not m:
        return FileResponse(path, media_type="video/mp4", headers={"Accept-Ranges": "bytes"})
    g1, g2 = m.groups()
    start = int(g1) if g1 else max(0, size - int(g2)) if g2 else 0
    end = min(int(g2), size - 1) if g2 else size - 1
    # Open-ended ranges ("bytes=N-") are answered in pieces; the player asks for the next one as it plays.
    # Streaming a whole recording over a slow tunnel held one of the browser's 6 connections per host for minutes,
    # and searches hung until the page was reloaded.
    if g1 and not g2:
        end = min(end, start + RANGE_PIECE - 1)
    if start >= size or start > end:
        raise HTTPException(416, "range not satisfiable")
    length = end - start + 1

    def body():
        with open(path, "rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                b = f.read(min(512 * 1024, left))
                if not b:
                    break
                left -= len(b)
                yield b

    return StreamingResponse(body(), status_code=206, media_type="video/mp4", headers={
        "Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes",
        "Content-Length": str(length), "Cache-Control": "public, max-age=3600"})


@app.api_route("/api/clip/{chunk_id}", methods=["GET", "HEAD"])
def clip(chunk_id: int, request: Request, full: bool = True):
    """The full source recording (made browser-playable) if it is on disk, else the chunk video."""
    from src.common import webvideo
    c = _one("select path, source from chunks where id=?", chunk_id)
    if not c:
        raise HTTPException(404, "no video record")
    video_path = None
    src = _resolve_video_path(c.get("source")) if full else None
    if src:
        playable = webvideo.ensure(src)
        if playable.suffix.lower() == ".mp4":
            video_path = playable
    if not video_path:
        chunk = _resolve_video_path(c.get("path"))
        video_path = webvideo.ensure(chunk) if chunk else None
    if not video_path or not video_path.exists():
        raise HTTPException(404, "no video file on disk")
    if request.method == "HEAD":
        return Response(status_code=200, headers={"Accept-Ranges": "bytes", "Content-Type": "video/mp4",
                                                  "Content-Length": str(video_path.stat().st_size)})
    return _range_response(video_path, request)


# Re-identification

def drop_closeups(db, rows, min_aspect=1.3):
    """Keep full-body-looking tracks: median box height/width (path_json = [frame, cx, cy, h, w]) >= min_aspect."""
    keep = []
    for r in rows:
        x = _row(db, "select path_json from tracks where id=?", r["track_row"])
        pj = json.loads(x["path_json"] or "[]") if x else []
        if pj and float(np.median([p[3] / max(p[4], 1.0) for p in pj])) >= min_aspect:
            keep.append(r)
    return keep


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
            if not t:
                cards.append(r)
                continue
            c = _card_track(t, r["score"])
            c.update(appearance_sim=r.get("appearance_sim"), st_valid=r.get("st_valid"),
                     time_gap_s=r.get("time_gap_s"), color_match=r.get("color_match"))
            cards.append(c)
        q = _track(db, tid)
        query = _card_track(q) if q else res.get("query")
        cards = _fold(db, _same_dataset(query, cards), k)
    finally:
        db.close()
    return dict(query=query, kind="vehicle", use_st=use_st, use_color=use_color, time_window_s=res.get("time_window_s"),
                synchronised_clock=(res.get("query") or {}).get("synchronised_clock"), results=cards)


@app.get("/api/reid/{tid}")
def reid_api(tid: int, mode: str = "any", k: int = 12, full_body: bool = True, use_st: bool = True, use_color: bool = False):
    """Same person on other cameras (appearance + gait, src/gait/reid.py). Vehicle tracks go to the vehicle ranker."""
    t = _one("select kind from tracks where id=?", tid)
    if t and t["kind"] == "vehicle":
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
        cards = []
        for r in drop_closeups(db, res["results"]) if full_body else res["results"]:
            t = _track(db, r["track_row"])
            if t:
                c = _card_track(t, r["score"])
                c.update(appearance_z=r["appearance_z"], gait_z=r["gait_z"])
                cards.append(c)
        q = _track(db, tid)
        query = _card_track(q) if q else None
        cards = _fold(db, _same_dataset(query, cards), k)
    finally:
        db.close()
    return dict(query=query, mode=mode, w_appearance=res["w_appearance"], note=res["note"], full_body_filter=full_body, results=cards)


# Live webcam gait demo (src/gait/live_webcam.py)

def _webcam():
    from src.gait import live_webcam
    return live_webcam


def _check(value, valid, name):
    if value not in valid:
        raise HTTPException(400, f"{name} must be one of {valid}")


@app.post("/api/webcam/start")
def webcam_start(mode: str = "cloth_change", camera_index: int = 0, gait_threshold: float | None = None):
    lw = _webcam()
    _check(mode, lw.VALID_MODES, "mode")
    sess = lw.get_session()
    if gait_threshold is not None:
        sess.gait_dist_threshold = float(gait_threshold)
    sess.start(source=camera_index, mode=mode)
    return sess.status()


@app.post("/api/webcam/stop")
def webcam_stop():
    sess = _webcam().get_session()
    sess.stop()
    return sess.status()


@app.post("/api/webcam/reset")
def webcam_reset():
    sess = _webcam().get_session()
    sess.reset()
    return sess.status()


@app.post("/api/webcam/mode")
def webcam_mode(mode: str):
    lw = _webcam()
    _check(mode, lw.VALID_MODES, "mode")
    sess = lw.get_session()
    sess.set_mode(mode)
    return sess.status()


@app.post("/api/webcam/threshold")
def webcam_threshold(gait_dist: float | None = None, fused_score: float | None = None):
    sess = _webcam().get_session()
    if gait_dist is not None:
        sess.gait_dist_threshold = max(0.15, min(1.20, float(gait_dist)))
    if fused_score is not None:
        sess.fused_score_threshold = max(0.50, min(0.98, float(fused_score)))
    return sess.status()


@app.post("/api/webcam/workflow")
def webcam_workflow(workflow: str, name: str | None = None):
    lw = _webcam()
    _check(workflow, lw.VALID_WORKFLOWS, "workflow")
    sess = lw.get_session()
    sess.set_workflow(workflow, name=name)
    return sess.status()


@app.post("/api/webcam/calibrate")
def webcam_calibrate():
    sess = _webcam().get_session()
    return {**sess.calibrate(), "status_info": sess.status()}


@app.post("/api/webcam/next_name")
def webcam_next_name(name: str = ""):
    sess = _webcam().get_session()
    sess.set_next_name(name)
    return sess.status()


@app.post("/api/webcam/rename")
def webcam_rename(person_id: int, name: str):
    sess = _webcam().get_session()
    if sess.rename_person(person_id, name) is None:
        raise HTTPException(404, f"Person #{person_id} not found or empty name")
    return sess.status()


@app.get("/api/webcam/events")
def webcam_events():
    return _webcam().get_session().status()


@app.get("/api/webcam/stream")
def webcam_stream():
    sess = _webcam().get_session()

    def frames():
        while sess._running:
            jpg = sess.latest_frame_jpeg()
            if jpg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.06)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/")
def index():
    # revalidate every load so a redeployed UI is never served stale from the browser cache
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


# Startup: load every model once so the first query does not wait for it

def _warm_text_search():
    from src.captions import text_index as T
    T.embed(["warmup query for surveillance retrieval"], query=True)
    for kind in KINDS:
        T.bm25_search(kind, "warmup text search", k=1)
    return "BGE text encoder and BM25 indexes"


def _warm_clip():
    import torch
    from src.captions import hybrid
    from src.common import clip as cutil
    from src.person import t2p
    cutil.embed_text(["surveillance camera person vehicle"])
    loaded = []
    for kind in ("person", "vehicle"):
        ft = hybrid.ft_model(kind)
        if ft:
            m, tok, dev = ft
            with torch.no_grad():
                t2p.txt_feat(m, tok, [f"a {kind} on surveillance camera"], dev)
            loaded.append(kind)
    return f"base CLIP on {cutil.DEV}, fine-tuned: {', '.join(loaded) or 'none'}"


def _warm_query_planner():
    from src.query import constraints, contextual, parser
    cp = constraints.corpus()
    contextual.cameras()
    parser.parse("person wearing a blue jacket walking left", use_llm=False)
    return f"{sum(len(d) for d in cp.docs.values())} captions loaded for constraint checks"


def _warm_qdrant():
    from src.index import vector_db
    return "collections: " + ", ".join(c.name for c in vector_db.client().get_collections().collections)


def _warm_vlm():
    """On a GPU node: the shared Qwen2.5-VL used by the LLM query planner and VLM verification."""
    import torch
    if not torch.cuda.is_available() or os.environ.get("PRELOAD_VLM", "1") != "1":
        return "skipped (no GPU or PRELOAD_VLM=0)"
    from src.captions import v2
    v2.load()
    return "Qwen2.5-VL on GPU"


@app.on_event("startup")
def preload_all_models():
    t0 = time.time()
    for name, warm in (("text search", _warm_text_search), ("clip", _warm_clip), ("query planner", _warm_query_planner),
                       ("qdrant", _warm_qdrant), ("vlm", _warm_vlm)):
        try:
            print(f"[startup] {name}: {warm()}", flush=True)
        except Exception as e:
            print(f"[startup] {name} not loaded: {e}", flush=True)
    WARM.update(done=True, secs=round(time.time() - t0, 2))
    print(f"[startup] ready in {WARM['secs']} s", flush=True)


@app.on_event("shutdown")
def shutdown_webcam():
    try:
        from src.gait.live_webcam import _SESSION
        if _SESSION is not None:
            _SESSION.stop()
    except Exception:
        pass
