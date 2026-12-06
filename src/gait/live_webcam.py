"""Live webcam gait demo: recognise a person who walks past the camera again.

Frames from a webcam (or a video file) are tracked with YOLOv8, full-body walking crops of each track are buffered,
turned into 64x64 silhouettes and a 4096-d DeepGaitV2 embedding (src/gait/og.py), optionally with a 512-d CLIP
appearance embedding, and matched against the people already seen in this session.

Modes: 'cloth_change' matches on gait only (works when clothes change); 'any' fuses appearance (70%) and gait (30%).
Workflows: 'auto' enrolls unknown people and recognises known ones, 'enroll' enrolls the next person (then switches
to 'recognize'), 'recognize' never enrolls and reports unknown visitors.
"""

import base64
import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from qdrant_client import models

from src.gait import og
from src.gait.index_gait import clean_sil
from src.index import vector_db

logger = logging.getLogger(__name__)

WEBCAM_DATASET = "webcam_live"
WEBCAM_ID_OFFSET = 9_000_000
VALID_MODES = ("cloth_change", "any")
VALID_WORKFLOWS = ("auto", "enroll", "recognize")
NO_MATCH = 1e6   # cost of a track/person pair that may not be matched
# box colours (OpenCV uses BGR)
RED, GREEN, BLUE, AMBER, GREY = (90, 90, 230), (46, 204, 113), (245, 130, 30), (0, 180, 255), (120, 125, 135)


@dataclass
class EnrolledPerson:
    person_id: int
    label: str
    gait_vecs: List[np.ndarray] = field(default_factory=list)
    app_vecs: List[np.ndarray] = field(default_factory=list)
    visit_count: int = 1
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    last_silhouette_b64: Optional[str] = None

    def mean_gait(self) -> Optional[np.ndarray]:
        return _unit_mean(self.gait_vecs)

    def best_gait_dist(self, vec: np.ndarray) -> Optional[float]:
        if not self.gait_vecs:
            return None
        return min(float(np.linalg.norm(vec - v)) for v in self.gait_vecs)

    def mean_app(self) -> Optional[np.ndarray]:
        return _unit_mean(self.app_vecs)

    def scores(self, gait_vec, app_vec, mode):
        """(gait distance, gait similarity, appearance similarity, fused score) of a walk against this person.
        Appearance and fused are None unless both sides have an appearance vector; fused only in 'any' mode."""
        g_dist = self.best_gait_dist(gait_vec)
        if g_dist is None:
            return None
        ma = self.mean_app()
        a_sim = float(np.dot(app_vec, ma)) if app_vec is not None and ma is not None else None
        g_sim = gait_similarity(g_dist)
        fused = 0.70 * max(0.0, a_sim) + 0.30 * g_sim if mode == "any" and a_sim is not None else None
        return g_dist, g_sim, a_sim, fused


def _unit_mean(vecs):
    if not vecs:
        return None
    v = np.mean(vecs, axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def gait_similarity(dist):
    """L2 distance between unit vectors (0..2) as a similarity in 0..1."""
    return max(0.0, 1.0 - dist ** 2 / 2.0)


@dataclass
class TrackBuffer:
    track_id: int
    crops: List[np.ndarray] = field(default_factory=list)
    centers: List[Tuple[float, float, float]] = field(default_factory=list)
    last_seen_frame: int = 0
    embedded_once: bool = False
    embed_pending: bool = False
    refined: bool = False
    assigned_person_id: Optional[int] = None
    assigned_returning: bool = False
    assigned_unknown: bool = False
    gait_vec: Optional[np.ndarray] = None
    flip_vec: Optional[np.ndarray] = None
    app_vec: Optional[np.ndarray] = None
    strip_b64: Optional[str] = None
    n_clean: int = 0


def _linear_sum_assignment(cost: np.ndarray) -> Tuple[List[int], List[int]]:
    """Exact O(n^3) Hungarian algorithm for minimum-cost bipartite matching (no scipy dependency)."""
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return [], []
    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(cost[i0 - 1, j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind, col_ind = [], []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind.append(int(p[j] - 1))
            col_ind.append(int(j - 1))

    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


def _max_box_overlap(idx: int, boxes: np.ndarray) -> float:
    """Return max intersection / self_area between box `idx` and all other boxes in the frame."""
    if len(boxes) <= 1:
        return 0.0
    x1, y1, x2, y2 = boxes[idx]
    area = max(1.0, float((x2 - x1) * (y2 - y1)))
    max_ov = 0.0
    for j, (ox1, oy1, ox2, oy2) in enumerate(boxes):
        if j == idx:
            continue
        ix1, iy1 = max(x1, ox1), max(y1, oy1)
        ix2, iy2 = min(x2, ox2), min(y2, oy2)
        if ix2 > ix1 and iy2 > iy1:
            ov = float((ix2 - ix1) * (iy2 - iy1)) / area
            if ov > max_ov:
                max_ov = ov
    return max_ov


def _encode_silhouette_strip(sils: List[np.ndarray], max_tiles: int = 8) -> Optional[str]:
    """Encode up to `max_tiles` 64x64 silhouettes as a horizontal PNG strip (base64 data URI)."""
    if not sils:
        return None
    idx = np.linspace(0, len(sils) - 1, min(len(sils), max_tiles)).astype(int)
    tiles = [cv2.cvtColor(sils[i], cv2.COLOR_GRAY2BGR) for i in idx]
    strip = np.hstack(tiles)
    ok, buf = cv2.imencode(".png", strip)
    if not ok:
        return None
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _detect_intel_ov_device() -> Optional[str]:
    """Detect Intel OpenVINO acceleration device (prefers Intel Arc iGPU, falls back to Intel CPU)."""
    if torch.cuda.is_available():
        return None
    try:
        import openvino as ov
        devs = ov.Core().available_devices
        if "GPU" in devs:
            return "intel:gpu"
        if "CPU" in devs:
            return "intel:cpu"
    except Exception:
        pass
    return None


PRETRAINED = Path("models/pretrained")
GAIT_CKPT = Path("models/finetuned/gait/deepgaitv2_gait3d_ft.pt")
T2P_CKPT = Path("models/finetuned/text2person/clip_t2p.pt")


def _first_existing(options, default):
    """First (name, value) in options whose file exists under models/pretrained; default otherwise."""
    for name, value in options:
        if (PRETRAINED / name).exists():
            return str(PRETRAINED / name), value
    return default


def _default_det_model(use_ov: bool = False) -> str:
    options = [("yolov8n_openvino_model", None)] if use_ov else []
    options.append(("yolov8n.pt", None))
    if torch.cuda.is_available():
        options.append(("yolov8m.pt", None))
    return _first_existing(options, ("yolov8n.pt", None))[0]


def _default_seg_model(use_ov: bool = False) -> Tuple[str, int]:
    """(model path, input size): the larger model at 480 px where it can run fast enough, else the nano at 320."""
    options = [("yolov8m-seg_openvino_model", 480), ("yolov8n-seg_openvino_model", 320)] if use_ov else []
    if torch.cuda.is_available():
        options.append(("yolov8m-seg.pt", 480))
    options.append(("yolov8n-seg.pt", 320))
    return _first_existing(options, ("yolov8n-seg.pt", 320))


class LiveGaitSession:
    """Thread-safe live webcam gait capture, enrollment, and returning-person matching."""

    def __init__(
        self,
        mode: str = "any",
        workflow: str = "auto",
        gait_dist_threshold: float = 0.60,
        fused_score_threshold: float = 0.80,
        min_clean_frames: int = 12,
        checkpoint_frames: int = 32,
        lost_frames_trigger: int = 15,
        min_aspect: float = 1.45,
        require_motion: bool = True,
        embed_fn: Optional[Callable] = None,
        app_embed_fn: Optional[Callable] = None,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}")
        if workflow not in VALID_WORKFLOWS:
            raise ValueError(f"workflow must be one of {VALID_WORKFLOWS}")
        self.mode = mode
        self.workflow = workflow
        self.gait_dist_threshold = float(gait_dist_threshold)
        self.fused_score_threshold = float(fused_score_threshold)
        self.min_clean_frames = int(min_clean_frames)
        self.checkpoint_frames = int(checkpoint_frames)
        self.lost_frames_trigger = int(lost_frames_trigger)
        self.min_aspect = float(min_aspect)
        self.require_motion = bool(require_motion)

        self._custom_embed_fn = embed_fn
        self._custom_app_embed_fn = app_embed_fn

        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._cap = None

        self._det_model = None
        self._seg_model = None
        self._seg_imgsz = 320
        self._gait_model = None
        self._t2p_model = None
        self._dev = "cuda" if torch.cuda.is_available() else "cpu"
        self._ov_device: Optional[str] = None
        self._embedding_busy = False
        self._embed_queue: queue.Queue = queue.Queue()
        self._embed_worker_started = False

        self._frame_idx = 0
        self._next_person_id = 1
        self._next_qdrant_id = WEBCAM_ID_OFFSET + 1
        self._active_lock_tid: Optional[int] = None
        self._next_name: Optional[str] = None
        self._buffers: Dict[int, TrackBuffer] = {}
        self._enrolled: Dict[int, EnrolledPerson] = {}
        self._events: List[Dict] = []
        self._latest_jpeg: Optional[bytes] = None
        self._banner_text: str = "Waiting for a person to walk across the camera..."
        self._banner_until: float = 0.0
        self._last_error: Optional[str] = None
        self._status_msg: str = "Idle"

    def set_mode(self, mode: str):
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}")
        with self._lock:
            self.mode = mode

    def set_workflow(self, workflow: str, name: Optional[str] = None):
        if workflow not in VALID_WORKFLOWS:
            raise ValueError(f"workflow must be one of {VALID_WORKFLOWS}")
        with self._lock:
            self.workflow = workflow
            if name is not None:
                clean = name.strip()
                self._next_name = clean or None

    def set_next_name(self, name: Optional[str]):
        clean = (name or "").strip()
        with self._lock:
            self._next_name = clean or None

    def rename_person(self, person_id: int, name: str) -> Optional[Dict]:
        clean = (name or "").strip()
        if not clean:
            return None
        with self._lock:
            person = self._enrolled.get(person_id)
            if person is None:
                return None
            old_label = person.label
            person.label = clean
            if old_label in self._banner_text:
                self._banner_text = self._banner_text.replace(old_label, clean)
            for ev in self._events:
                if ev.get("person_id") == person_id:
                    ev["label"] = clean
                    if ev.get("returning"):
                        ev["message"] = f"{clean} has already come {ev['prior_visits']} time(s) before!"
                    else:
                        ev["message"] = f"New identity captured & enrolled: {clean}"
            return {"person_id": person_id, "old_label": old_label, "label": clean}

    def _ensure_models(self):
        if self._dev == "cpu":
            torch.set_num_threads(min(6, os.cpu_count() or 4))
            if self._ov_device is None:
                self._ov_device = _detect_intel_ov_device()
                if self._ov_device:
                    logger.info(f"Using Intel OpenVINO acceleration on {self._ov_device}")

        use_ov = self._ov_device is not None
        if self._custom_embed_fn is None:
            if self._gait_model is None:
                self._status_msg = "Loading DeepGaitV2..."
                ckpt = str(GAIT_CKPT) if GAIT_CKPT.exists() else None
                self._gait_model, _ = og.load("deepgaitv2_gait3d", self._dev, ckpt=ckpt)
            if self._seg_model is None:
                from ultralytics import YOLO
                seg_path, seg_sz = _default_seg_model(use_ov=use_ov)
                self._seg_imgsz = seg_sz
                self._status_msg = f"Loading YOLOv8-seg ({self._ov_device or self._dev}, {seg_sz}px)..."
                self._seg_model = YOLO(seg_path, task="segment")
        if self._det_model is None:
            from ultralytics import YOLO
            self._status_msg = f"Loading YOLOv8 tracker ({self._ov_device or self._dev})..."
            self._det_model = YOLO(_default_det_model(use_ov=use_ov), task="detect")

    def _extract_gait_embedding(self, crops: List[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str], int]:
        """Segment crops -> 64x64 silhouettes -> 4096-d L2-normalized DeepGaitV2 vectors (orig + h-flip)."""
        if self._custom_embed_fn is not None:
            res = self._custom_embed_fn(crops)
            if len(res) == 4:
                return res
            v, strip, n = res
            return v, None, strip, n

        sils: List[np.ndarray] = []
        seg_kwargs = dict(imgsz=self._seg_imgsz, classes=[0], retina_masks=True, verbose=False)
        if self._ov_device:
            seg_kwargs["device"] = self._ov_device
        else:
            seg_kwargs["half"] = (self._dev == "cuda")

        # OpenVINO exported models with static batch=1 run fastest per-crop
        step = 1 if self._ov_device else 16
        for i in range(0, len(crops), step):
            batch = crops[i] if step == 1 else crops[i:i + step]
            results = self._seg_model.predict(batch, **seg_kwargs)
            for r in results:
                if r.masks is None or len(r.masks.data) == 0:
                    continue
                d = r.masks.data
                areas = d.flatten(1).sum(1)
                if len(areas) >= 2:
                    top2 = torch.topk(areas, 2).values
                    # skip crops where a second person covers a large part
                    if float(top2[1]) >= 0.35 * float(top2[0]):
                        continue
                k = int(areas.argmax())
                m = (d[k] > 0.5).byte().mul(255).cpu().numpy()
                s = clean_sil(m, min_asp=1.0)
                if s is not None:
                    sils.append(s)

        if len(sils) < self.min_clean_frames:
            return None, None, None, len(sils)

        sils_orig = np.stack(sils)
        sils_flip = np.stack([cv2.flip(s, 1) for s in sils])
        x_orig = torch.from_numpy(sils_orig).to(self._dev).float().div_(255)[:, :, 10:-10].unsqueeze(0)
        x_flip = torch.from_numpy(sils_flip).to(self._dev).float().div_(255)[:, :, 10:-10].unsqueeze(0)
        x_both = torch.cat([x_orig, x_flip], dim=0)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=(self._dev == "cuda")):
            feats = og.embed(self._gait_model, x_both).float().cpu().numpy()
        emb = feats[0].reshape(-1)
        emb = emb / (np.linalg.norm(emb) + 1e-9)
        emb_flip = feats[1].reshape(-1)
        emb_flip = emb_flip / (np.linalg.norm(emb_flip) + 1e-9)
        strip_b64 = _encode_silhouette_strip(sils)
        return emb.astype(np.float32), emb_flip.astype(np.float32), strip_b64, len(sils)

    def _extract_app_embedding(self, crops: List[np.ndarray]) -> Optional[np.ndarray]:
        """Extract 512-d L2-normalized CLIP appearance vector from sampled crops."""
        if self._custom_app_embed_fn is not None:
            return self._custom_app_embed_fn(crops)
        if not crops:
            return None

        idx = np.linspace(0, len(crops) - 1, min(len(crops), 6)).astype(int)
        sample_imgs = [crops[i] for i in idx]

        try:
            from PIL import Image
            import torch.nn.functional as F

            if T2P_CKPT.exists():
                from src.person import t2p
                if self._t2p_model is None:
                    self._t2p_model = t2p.load(str(T2P_CKPT), self._dev)[0].eval()
                xs = torch.stack([
                    t2p.prep(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
                    for im in sample_imgs
                ]).to(self._dev)
                with torch.no_grad():
                    feats = t2p.img_feat(self._t2p_model, xs).float()
                v = F.normalize(F.normalize(feats, dim=-1).mean(0), dim=0).cpu().numpy()
                return v.astype(np.float32)

            # no fine-tuned checkpoint: base CLIP
            from src.common import clip as cutil
            m, p = cutil._load()
            pils = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in sample_imgs]
            with torch.no_grad():
                if hasattr(m, "encode_image"):
                    ims = torch.stack([p(im) for im in pils]).to(cutil.DEV)
                    f = m.encode_image(ims)
                else:
                    f = m.visual_projection(m.vision_model(**p(images=pils, return_tensors="pt").to(cutil.DEV)).pooler_output)
                v = F.normalize(F.normalize(f.float(), dim=-1).mean(0), dim=0).cpu().numpy()
            return v.astype(np.float32)
        except Exception as e:
            logger.warning(f"Appearance embedding fallback failed: {e}")
            return None

    def _upsert_qdrant(self, gait_vec: np.ndarray, app_vec: Optional[np.ndarray], person_id: int, n_clean: int):
        """Store live webcam crossing vectors in Qdrant isolated to dataset='webcam_live'."""
        try:
            qid = self._next_qdrant_id
            self._next_qdrant_id += 1
            now = time.time()
            payload = {
                "track_row": qid,
                "person_id": person_id,
                "camera": "webcam_0",
                "dataset": WEBCAM_DATASET,
                "chunk_id": 0,
                "start_s": now,
                "end_s": now,
                "motion": "walking",
                "gait_n": n_clean,
            }
            vector_db.upsert("person_gait", [qid], [gait_vec.tolist()], [payload])
            if app_vec is not None:
                vector_db.upsert("person_ft", [qid], [app_vec.tolist()], [payload])
        except Exception as e:
            logger.warning(f"Could not upsert live webcam vector to Qdrant: {e}")

    def _fused_gait_limit(self) -> float:
        """In 'any' mode a match also needs a plausible gait distance, looser than the gait-only threshold."""
        return max(self.gait_dist_threshold + 0.18, 0.75)

    def _match_or_enroll(
        self,
        track_id: int,
        gait_vec: np.ndarray,
        app_vec: Optional[np.ndarray],
        strip_b64: Optional[str],
        n_clean: int,
        flip_vec: Optional[np.ndarray] = None,
    ) -> Dict:
        """Match a walk against the people seen so far: a returning person, an unknown visitor ('recognize'
        workflow), or a new person to enroll."""
        now = time.time()
        best_pid = None
        best_gait_dist = second_gait_dist = float("inf")
        best_score = second_score = -1.0
        best_app_sim = None
        n_eligible = 0

        with self._lock:
            mode, workflow = self.mode, self.workflow
            # one person cannot be on two tracks in the same frame
            active_person_ids = {
                b.assigned_person_id for tid, b in self._buffers.items()
                if tid != track_id and b.assigned_person_id is not None and self._frame_idx - b.last_seen_frame <= 2
            }
            if workflow != "enroll":
                for pid, person in self._enrolled.items():
                    sc = None if pid in active_person_ids else person.scores(gait_vec, app_vec, mode)
                    if sc is None:
                        continue
                    g_dist, g_sim, a_sim, fused = sc
                    n_eligible += 1
                    if fused is not None:
                        if fused > best_score:
                            second_score, second_gait_dist = best_score, best_gait_dist
                            best_score, best_pid, best_gait_dist, best_app_sim = fused, pid, g_dist, a_sim
                        elif fused > second_score:
                            second_score = fused
                    elif g_dist < best_gait_dist:
                        second_gait_dist, second_score = best_gait_dist, best_score
                        best_gait_dist, best_score, best_pid, best_app_sim = g_dist, g_sim, pid, a_sim
                    elif g_dist < second_gait_dist:
                        second_gait_dist = g_dist

            # a match must pass the threshold and clearly beat the runner-up
            is_match = False
            if workflow != "enroll" and best_pid is not None:
                if mode == "any" and best_app_sim is not None:
                    margin_ok = n_eligible < 2 or best_score - second_score >= 0.03
                    is_match = (best_score >= self.fused_score_threshold and best_gait_dist <= self._fused_gait_limit()
                                and margin_ok)
                else:
                    margin_ok = n_eligible < 2 or second_gait_dist - best_gait_dist >= 0.04
                    is_match = best_gait_dist <= self.gait_dist_threshold and margin_ok

            event = dict(
                event_id=len(self._events) + 1, timestamp=now, track_id=track_id, mode=mode, workflow=workflow,
                gait_distance=None if best_pid is None else round(best_gait_dist, 3),
                gait_similarity=None if best_pid is None else round(gait_similarity(best_gait_dist), 3),
                appearance_similarity=None if best_app_sim is None else round(best_app_sim, 3),
                confidence_pct=None, n_clean_frames=n_clean, silhouette_strip=strip_b64,
            )
            closest_label = self._enrolled[best_pid].label if best_pid is not None else None
            if is_match:
                person = self._enrolled[best_pid]
                prior_visits = person.visit_count
                person.visit_count += 1
                person.last_seen = now
                # only confident matches in 'auto' add a prototype, so a wrong match cannot poison the gallery
                if workflow == "auto" and len(person.gait_vecs) < 3 and best_gait_dist <= 0.85 * self.gait_dist_threshold:
                    person.gait_vecs.append(gait_vec)
                    if app_vec is not None:
                        person.app_vecs.append(app_vec)
                if strip_b64:
                    person.last_silhouette_b64 = strip_b64
                event.update(person_id=person.person_id, label=person.label, returning=True, unknown=False,
                             visit_count=person.visit_count, prior_visits=prior_visits,
                             message=f"{person.label} has already come {prior_visits} time(s) before!",
                             confidence_pct=round(min(99.0, max(5.0, best_score * 100.0)), 1))
                self._show_banner(f"RETURNING: {person.label} — Already visited {prior_visits}x before!", now + 6.0)
            elif workflow == "recognize":
                # recognize never enrolls: report an unknown visitor instead
                event.update(person_id=None, label="Unknown Visitor", returning=False, unknown=True, visit_count=0,
                             prior_visits=0, closest_label=closest_label,
                             message=f"Unknown Visitor (did not match {len(self._enrolled)} enrolled IDs)")
                self._show_banner("UNKNOWN VISITOR: No match in enrolled gallery", now + 4.0)
            else:
                pid = self._next_person_id
                self._next_person_id += 1
                label = self._next_name or f"Person #{pid}"
                self._next_name = None
                self._enrolled[pid] = EnrolledPerson(
                    person_id=pid, label=label,
                    gait_vecs=[gait_vec] + ([flip_vec] if flip_vec is not None else []),
                    app_vecs=[app_vec] if app_vec is not None else [],
                    first_seen=now, last_seen=now, last_silhouette_b64=strip_b64,
                )
                if workflow == "enroll":
                    self.workflow = "recognize"   # after enrolling the named person, recognise from now on
                event.update(person_id=pid, label=label, returning=False, unknown=False, visit_count=1, prior_visits=0,
                             closest_label=closest_label, message=f"New identity captured & enrolled: {label}")
                self._show_banner(f"NEW SUBJECT: {label} gait signature enrolled", now + 5.0)

            self._events.insert(0, event)
            del self._events[50:]

        if event["person_id"] is not None:
            self._upsert_qdrant(gait_vec, app_vec, event["person_id"], n_clean)
        return event

    def _show_banner(self, text: str, until: float):
        self._banner_text, self._banner_until = text, until

    def _has_walking_motion(self, buf: TrackBuffer) -> bool:
        """Require actual walking displacement across the buffer so standing still isn't enrolled as gait."""
        if not self.require_motion:
            return True
        if len(buf.centers) < 2:
            return False
        xs = [c[0] for c in buf.centers]
        bhs = [c[2] for c in buf.centers]
        dx = max(xs) - min(xs)
        med_bh = float(np.median(bhs))
        return dx >= max(16.0, 0.18 * med_bh)

    def _ensure_embed_worker(self):
        if self._embed_worker_started:
            return
        self._embed_worker_started = True

        def _loop():
            while True:
                buf, crops_snap = self._embed_queue.get()
                self._embedding_busy = True
                try:
                    self._run_finalize(buf, crops_snap)
                except Exception as e:
                    logger.warning(f"Background gait finalize error: {e}")
                finally:
                    buf.embed_pending = False
                    self._embedding_busy = not self._embed_queue.empty()
                    if self._active_lock_tid == buf.track_id:
                        self._active_lock_tid = None
                    self._embed_queue.task_done()

        threading.Thread(target=_loop, daemon=True).start()

    def _finalize_track(self, buf: TrackBuffer):
        """Run gait (+ optional appearance) embedding on a completed/checkpointed tracklet."""
        if len(buf.crops) < self.min_clean_frames or buf.embed_pending:
            return
        crops_snap = list(buf.crops[:64])
        if self._custom_embed_fn is not None:
            self._run_finalize(buf, crops_snap)
            return

        buf.embed_pending = True
        self._ensure_embed_worker()
        self._embed_queue.put((buf, crops_snap))

    def _reconcile_assignments(self):
        """Assign people to all visible tracks at once (Hungarian, one person per track), so two or three people in
        the frame never take each other's IDs."""
        with self._lock:
            if self.workflow == "enroll" or not self._enrolled:
                return
            active_bufs = [b for b in self._buffers.values()
                           if b.gait_vec is not None and self._frame_idx - b.last_seen_frame <= 4]
            if len(active_bufs) < 2:
                return
            pids = sorted(self._enrolled)
            cost = np.full((len(active_bufs), len(pids)), NO_MATCH, dtype=np.float64)
            for i, b in enumerate(active_bufs):
                for j, pid in enumerate(pids):
                    sc = self._enrolled[pid].scores(b.gait_vec, b.app_vec, self.mode)
                    if sc is None:
                        continue
                    g_dist, _, _, fused = sc
                    if fused is not None:
                        if fused < self.fused_score_threshold or g_dist > self._fused_gait_limit():
                            continue
                        c = 1.0 - fused
                    elif g_dist <= self.gait_dist_threshold:
                        c = g_dist
                    else:
                        continue
                    if b.assigned_person_id == pid:
                        c -= 0.03   # small bonus for keeping the current ID, so labels do not flicker
                    cost[i, j] = c

            assigned = {i: pids[j] for i, j in zip(*_linear_sum_assignment(cost)) if cost[i, j] < NO_MATCH}
            for i, b in enumerate(active_bufs):
                if i in assigned:
                    if b.assigned_person_id != assigned[i]:
                        b.assigned_person_id = assigned[i]
                        b.assigned_returning, b.assigned_unknown = True, False
                elif self.workflow == "recognize":
                    b.assigned_person_id = None
                    b.assigned_returning, b.assigned_unknown = False, True

    def _run_finalize(self, buf: TrackBuffer, crops_snap: List[np.ndarray]):
        gait_vec, flip_vec, strip_b64, n_clean = self._extract_gait_embedding(crops_snap)
        if gait_vec is None:
            return
        app_vec = None
        if self.mode == "any" or self._custom_app_embed_fn is not None:
            app_vec = self._extract_app_embedding(crops_snap)
        buf.gait_vec = gait_vec
        buf.flip_vec = flip_vec
        buf.app_vec = app_vec
        buf.strip_b64 = strip_b64
        buf.n_clean = n_clean
        event = self._match_or_enroll(buf.track_id, gait_vec, app_vec, strip_b64, n_clean, flip_vec=flip_vec)
        buf.embedded_once = True
        buf.assigned_person_id = event["person_id"]
        buf.assigned_returning = event["returning"]
        buf.assigned_unknown = bool(event.get("unknown", False))
        self._reconcile_assignments()

    def _is_full_body(self, x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> bool:
        """Return True only if the entire person (head to feet) is inside the frame with standing/walking proportions."""
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0 or min(bw, bh) < 32:
            return False
        if bh < int(0.25 * h):
            return False
        if (bh / bw) < self.min_aspect:
            return False
        margin_y = max(6, int(0.02 * h))
        margin_x = 4
        if y1 <= margin_y or y2 >= (h - margin_y):
            return False
        if x1 <= margin_x or x2 >= (w - margin_x):
            return False
        return True

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single BGR frame, update track buffers, and return annotated BGR frame."""
        self._frame_idx += 1
        h, w = frame.shape[:2]
        annotated = frame.copy()

        track_kwargs = dict(
            tracker="botsort.yaml",
            classes=[0],
            persist=True,
            imgsz=320,
            verbose=False,
        )
        if self._ov_device:
            track_kwargs["device"] = self._ov_device
        try:
            results = self._det_model.track(frame, **track_kwargs)
        except Exception:
            track_kwargs["tracker"] = "bytetrack.yaml"
            results = self._det_model.track(frame, **track_kwargs)

        active_ids = set()
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            tids = results[0].boxes.id.int().cpu().tolist()

            # enrolling records one person (the largest full-body track); the other workflows handle everyone
            if self.workflow == "enroll" and self._active_lock_tid is None:
                best_area = -1
                best_tid = None
                for box, tid in zip(boxes, tids):
                    x1, y1, x2, y2 = [int(v) for v in box]
                    if self._is_full_body(x1, y1, x2, y2, w, h):
                        existing = self._buffers.get(tid)
                        if existing is None or not existing.embedded_once:
                            area = (x2 - x1) * (y2 - y1)
                            if area > best_area:
                                best_area = area
                                best_tid = tid
                if best_tid is not None:
                    self._active_lock_tid = best_tid

            for idx_b, (box, tid) in enumerate(zip(boxes, tids)):
                x1, y1, x2, y2 = [int(v) for v in box]
                full_body = self._is_full_body(x1, y1, x2, y2, w, h)
                occluded = _max_box_overlap(idx_b, boxes) > 0.15
                active_ids.add(tid)

                buf = self._buffers.get(tid)
                if buf is None:
                    buf = TrackBuffer(track_id=tid, last_seen_frame=self._frame_idx)
                    self._buffers[tid] = buf
                buf.last_seen_frame = self._frame_idx

                is_target = (tid == self._active_lock_tid) if self.workflow == "enroll" else True
                if is_target and not buf.refined and not buf.embed_pending and full_body and not occluded and len(buf.crops) < 64:
                    crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                    if crop.size > 0:
                        buf.crops.append(crop)
                        buf.centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0, float(y2 - y1)))

                # embed once enough walking frames are buffered; 'recognize' re-checks once with a longer window
                has_motion = self._has_walking_motion(buf)
                refine_target = min(64, self.checkpoint_frames + 16)
                if is_target and not buf.embed_pending and has_motion:
                    if not buf.embedded_once and len(buf.crops) >= self.checkpoint_frames:
                        self._finalize_track(buf)
                        if self._custom_embed_fn is not None and self.workflow == "enroll":
                            self._active_lock_tid = None
                    elif buf.embedded_once and not buf.refined and self.workflow == "recognize" and len(buf.crops) >= refine_target:
                        buf.refined = True
                        self._finalize_track(buf)
                elif is_target and not buf.embedded_once and not has_motion and len(buf.crops) >= self.checkpoint_frames:
                    # standing still: drop the oldest frame so a static pose never becomes a gait signature
                    buf.crops.pop(0)
                    if buf.centers:
                        buf.centers.pop(0)

                if buf.assigned_unknown:
                    color = RED
                    tag = f"UNKNOWN VISITOR (Track #{tid})"
                elif buf.assigned_person_id is not None:
                    p = self._enrolled.get(buf.assigned_person_id)
                    plabel = p.label if p else f"Person #{buf.assigned_person_id}"
                    id_tag = f"{plabel} [ID #{buf.assigned_person_id}]" if plabel != f"Person #{buf.assigned_person_id}" else plabel
                    if buf.assigned_returning:
                        color = GREEN
                        vc = p.visit_count if p else 2
                        tag = f"RE-ID MATCH: {id_tag} (Visit #{vc})"
                    else:
                        color = BLUE
                        tag = f"NEW ID: {id_tag} (Enrolled)"
                elif not full_body:
                    color = GREY
                    tag = f"TRACK #{tid} (Not full body - step back)"
                elif occluded:
                    color = GREY
                    tag = f"TRACK #{tid} (Occluded - pausing)"
                elif buf.embed_pending:
                    color = AMBER
                    tag = f"IDENTIFYING #{tid}..." if self.workflow == "recognize" else f"ANALYZING #{tid}..."
                elif is_target:
                    color = AMBER
                    if len(buf.crops) >= self.min_clean_frames and not has_motion:
                        tag = f"TRACK #{tid} (Standstill - walk across)"
                    elif self.workflow == "recognize":
                        tag = f"SCANNING #{tid} ({len(buf.crops)}/{self.checkpoint_frames})"
                    else:
                        tag = f"RECORDING GAIT #{tid} ({len(buf.crops)}/{self.checkpoint_frames})"
                else:
                    color = GREY   # waiting for its turn while another person is enrolled
                    tag = f"TRACK #{tid} (Waiting)"

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3 if (is_target or buf.assigned_person_id is not None) else 1)
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
                pill_y1 = max(44, y1 - th - 12)
                cv2.rectangle(annotated, (x1, pill_y1), (min(w, x1 + tw + 14), pill_y1 + th + 10), color, -1)
                cv2.putText(annotated, tag, (x1 + 7, pill_y1 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (15, 15, 15), 2)

        # tracks that left the frame: embed what they recorded, then forget them
        for tid in list(self._buffers.keys()):
            if tid in active_ids:
                continue
            buf = self._buffers[tid]
            if self._frame_idx - buf.last_seen_frame >= self.lost_frames_trigger:
                if (self.workflow != "enroll" or tid == self._active_lock_tid):
                    if not buf.embedded_once and not buf.embed_pending and len(buf.crops) >= self.min_clean_frames and self._has_walking_motion(buf):
                        self._finalize_track(buf)
                if tid == self._active_lock_tid:
                    self._active_lock_tid = None
                del self._buffers[tid]

        # status banner across the top of the frame
        now = time.time()
        lock_buf = self._buffers.get(self._active_lock_tid) if self._active_lock_tid is not None else None
        scanning_bufs = [
            self._buffers[tid]
            for tid in active_ids
            if tid in self._buffers and not self._buffers[tid].embedded_once and len(self._buffers[tid].crops) > 0
        ]
        visible_assigned = [
            self._buffers[tid]
            for tid in active_ids
            if tid in self._buffers and (self._buffers[tid].assigned_person_id is not None or self._buffers[tid].assigned_unknown)
        ]
        if self._embedding_busy:
            banner = "IDENTIFYING GAIT: Running DeepGaitV2..." if self.workflow == "recognize" else "ANALYZING GAIT: Running DeepGaitV2..."
            bg = (0, 130, 220)
            fg = (255, 255, 255)
        elif visible_assigned:
            parts = []
            any_ret = False
            any_new = False
            for vb in visible_assigned:
                if vb.assigned_unknown:
                    parts.append("Unknown Visitor")
                else:
                    p = self._enrolled.get(vb.assigned_person_id)
                    plabel = p.label if p else f"Person #{vb.assigned_person_id}"
                    if vb.assigned_returning:
                        any_ret = True
                        vc = p.visit_count if p else 2
                        parts.append(f"{plabel} (Visit #{vc})")
                    else:
                        any_new = True
                        parts.append(f"{plabel} (New)")
            prefix = "RETURNING: " if any_ret else ("ENROLLED: " if any_new else "VISITOR: ")
            banner = prefix + " | ".join(parts)
            bg = (25, 135, 70) if any_ret else ((180, 95, 20) if any_new else (50, 50, 175))
            fg = (255, 255, 255)
        elif self.workflow == "enroll" and lock_buf is not None and not lock_buf.embedded_once:
            name_hint = f" for '{self._next_name}'" if self._next_name else ""
            banner = f"ENROLLING NEW GAIT{name_hint}: Focusing on Track #{lock_buf.track_id} ({len(lock_buf.crops)}/{self.checkpoint_frames} frames)"
            bg = (0, 130, 220)
            fg = (255, 255, 255)
        elif scanning_bufs:
            b0 = scanning_bufs[0]
            if self.workflow == "recognize":
                banner = f"IDENTIFYING ({len(scanning_bufs)} person(s)): Track #{b0.track_id} ({len(b0.crops)}/{self.checkpoint_frames} frames)"
            else:
                banner = f"SCANNING GAIT ({len(scanning_bufs)} person(s)): Track #{b0.track_id} ({len(b0.crops)}/{self.checkpoint_frames} frames)"
            bg = (0, 110, 190)
            fg = (255, 255, 255)
        elif now < self._banner_until:
            banner = self._banner_text
            bg = (25, 135, 70) if "RETURNING" in banner else (180, 95, 20)
            fg = (255, 255, 255)
        else:
            wf_label = "Recognize Only" if self.workflow == "recognize" else ("Enroll Next" if self.workflow == "enroll" else "Auto")
            banner = f"READY [{wf_label} | {'Gait Only' if self.mode == 'cloth_change' else 'Appearance + Gait'}] — Walk across camera"
            bg = (15, 20, 30)
            fg = (220, 225, 235)
        cv2.rectangle(annotated, (0, 0), (w, 42), bg, -1)
        cv2.putText(annotated, banner, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, fg, 2)

        ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self._latest_jpeg = jpg.tobytes()
        return annotated

    def _open_capture(self, source):
        """Open VideoCapture with Windows DirectShow/MSMF fallback and frame-grab verification."""
        if isinstance(source, str):
            cap = cv2.VideoCapture(source)
            return cap if cap.isOpened() else None

        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(int(source), backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # Verify the backend can actually grab a frame (avoids Windows MSMF 'can't grab frame' hangs)
            for _ in range(10):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap
                time.sleep(0.05)
            cap.release()
        return None

    def _run_loop(self, source):
        try:
            self._ensure_models()
            self._status_msg = "Opening camera..."
            cap = self._open_capture(source)
            if cap is None:
                self._last_error = (
                    f"Could not grab frame from camera {source}. "
                    "Close any other app using the webcam, check Windows Camera privacy permissions, "
                    "or try a different camera index."
                )
                self._status_msg = "Camera error"
                self._running = False
                return
            self._cap = cap
            self._status_msg = "Running"
            fail_count = 0
            while self._running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    if isinstance(source, str):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    fail_count += 1
                    if fail_count >= 30:
                        logger.warning("Repeated frame grab failures; attempting camera reopen...")
                        cap.release()
                        cap = self._open_capture(source)
                        if cap is None:
                            self._last_error = "Lost connection to webcam (couldn't grab frame)."
                            self._status_msg = "Camera error"
                            break
                        self._cap = cap
                        fail_count = 0
                    time.sleep(0.05)
                    continue
                fail_count = 0
                self.process_frame(frame)
        except Exception as e:
            logger.exception("Live webcam loop error")
            self._last_error = str(e)
            self._status_msg = f"Error: {e}"
        finally:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._running = False

    def start(self, source=0, mode: Optional[str] = None):
        if mode is not None:
            self.set_mode(mode)
        if self._running:
            return
        self._last_error = None
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, args=(source,), daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._status_msg = "Stopped"

    def reset(self):
        """Clear enrolled webcam identities, event history, and Qdrant webcam_live vectors."""
        with self._lock:
            self._buffers.clear()
            self._enrolled.clear()
            self._events.clear()
            self._next_person_id = 1
            self._active_lock_tid = None
            self._next_name = None
            self._banner_text = "Session reset. Ready for next demo."
            self._banner_until = time.time() + 3.0
        try:
            c = vector_db.client()
            flt = models.Filter(must=[models.FieldCondition(key="dataset", match=models.MatchValue(value=WEBCAM_DATASET))])
            for coll in ("person_gait", "person_ft"):
                c.delete(coll, points_selector=models.FilterSelector(filter=flt))
        except Exception as e:
            logger.warning(f"Could not clear Qdrant webcam_live vectors: {e}")

    def calibrate(self) -> Dict:
        """Auto-calibrate gait_dist_threshold from enrolled session identities."""
        with self._lock:
            pids = sorted(self._enrolled.keys())
            if len(pids) < 2:
                return {"calibrated": False, "reason": "Need at least 2 enrolled people to calibrate.", "gait_dist_threshold": self.gait_dist_threshold}
            inter = []
            for i in range(len(pids)):
                for j in range(i + 1, len(pids)):
                    g1 = self._enrolled[pids[i]].mean_gait()
                    g2 = self._enrolled[pids[j]].mean_gait()
                    if g1 is not None and g2 is not None:
                        inter.append(float(np.linalg.norm(g1 - g2)))
            intra = []
            for pid in pids:
                vs = self._enrolled[pid].gait_vecs
                if len(vs) >= 2:
                    for i in range(len(vs)):
                        for j in range(i + 1, len(vs)):
                            intra.append(float(np.linalg.norm(vs[i] - vs[j])))
            if not inter:
                return {"calibrated": False, "reason": "Insufficient gait vectors.", "gait_dist_threshold": self.gait_dist_threshold}
            min_inter = min(inter)
            if intra:
                max_intra = max(intra)
                new_t = round(0.5 * (max_intra + min_inter), 3)
            else:
                new_t = round(0.80 * min_inter, 3)
            self.gait_dist_threshold = max(0.25, min(0.85, new_t))
            return {
                "calibrated": True,
                "min_inter_dist": round(min_inter, 3),
                "max_intra_dist": round(max(intra), 3) if intra else None,
                "gait_dist_threshold": self.gait_dist_threshold,
            }

    def status(self) -> Dict:
        with self._lock:
            lock_buf = self._buffers.get(self._active_lock_tid) if self._active_lock_tid is not None else None
            recording = None
            if lock_buf is not None and not lock_buf.embedded_once:
                recording = {
                    "track_id": lock_buf.track_id,
                    "frames": len(lock_buf.crops),
                    "target": self.checkpoint_frames,
                }
            return {
                "running": self._running,
                "status": self._status_msg,
                "accel": self._ov_device or self._dev,
                "seg_imgsz": self._seg_imgsz,
                "embedding_busy": self._embedding_busy,
                "error": self._last_error,
                "mode": self.mode,
                "workflow": self.workflow,
                "next_name": self._next_name,
                "recording": recording,
                "gait_dist_threshold": self.gait_dist_threshold,
                "fused_score_threshold": self.fused_score_threshold,
                "enrolled_count": len(self._enrolled),
                "enrolled": [
                    {
                        "person_id": p.person_id,
                        "label": p.label,
                        "visit_count": p.visit_count,
                        "first_seen": p.first_seen,
                        "last_seen": p.last_seen,
                        "last_silhouette_strip": p.last_silhouette_b64,
                    }
                    for p in sorted(self._enrolled.values(), key=lambda x: x.person_id)
                ],
                "events": list(self._events),
            }

    def latest_frame_jpeg(self) -> Optional[bytes]:
        return self._latest_jpeg


_SESSION: Optional[LiveGaitSession] = None


def get_session() -> LiveGaitSession:
    global _SESSION
    if _SESSION is None:
        _SESSION = LiveGaitSession()
    return _SESSION
