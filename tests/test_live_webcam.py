"""Unit and integration tests for Live Webcam Gait Recognition Demo."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.gait import live_webcam as lw


class _FakeBoxes:
    def __init__(self, xyxy, ids):
        import torch
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.id = torch.tensor(ids, dtype=torch.int32)


class _FakeResult:
    def __init__(self, xyxy, ids):
        self.boxes = _FakeBoxes(xyxy, ids) if xyxy else None


class _FakeDetector:
    """Simulates ByteTrack output across frames."""
    def __init__(self, script):
        self.script = script
        self.idx = 0

    def track(self, frame, **kwargs):
        if self.idx >= len(self.script):
            return [_FakeResult([], [])]
        xyxy, ids = self.script[self.idx]
        self.idx += 1
        return [_FakeResult(xyxy, ids)]


def _unit(seed, dim=4096):
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _walk_boxes(tid, n=5, start_x=40, step=15):
    """Generate a sequence of moving full-body boxes on a 400x300 frame."""
    return [([[start_x + i * step, 20, start_x + i * step + 100, 260]], [tid]) for i in range(n)]


def test_gait_only_enroll_and_returning_person(monkeypatch):
    """Verify Person #1 is enrolled on first crossing and recognized as returning on second crossing."""
    monkeypatch.setattr(lw.vector_db, "upsert", lambda *a, **kw: None)

    v_p1_a = _unit(1)
    v_p1_b = v_p1_a + 0.05 * _unit(99)
    v_p1_b = v_p1_b / np.linalg.norm(v_p1_b)
    v_p2 = _unit(2)

    gait_seq = [v_p1_a, v_p2, v_p1_b]
    calls = {"n": 0}

    def fake_embed(crops):
        v = gait_seq[calls["n"]]
        calls["n"] += 1
        return v, "data:image/png;base64,AAAA", len(crops)

    sess = lw.LiveGaitSession(
        mode="cloth_change",
        gait_dist_threshold=0.80,
        min_clean_frames=4,
        checkpoint_frames=5,
        lost_frames_trigger=2,
        embed_fn=fake_embed,
    )

    script = (
        _walk_boxes(1, 5)
        + [([], [])] * 2
        + _walk_boxes(2, 5)
        + [([], [])] * 2
        + _walk_boxes(3, 5)
        + [([], [])] * 2
    )
    sess._det_model = _FakeDetector(script)

    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    for _ in range(len(script)):
        sess.process_frame(frame)

    st = sess.status()
    assert st["enrolled_count"] == 2
    assert len(st["events"]) == 3

    ev_return, ev_p2, ev_p1 = st["events"]
    assert ev_p1["returning"] is False and ev_p1["person_id"] == 1
    assert ev_p2["returning"] is False and ev_p2["person_id"] == 2
    assert ev_return["returning"] is True
    assert ev_return["person_id"] == 1
    assert ev_return["visit_count"] == 2
    assert "already come 1 time(s) before" in ev_return["message"]


def test_fused_mode_uses_appearance_and_gait(monkeypatch):
    """Verify 'any' mode fuses appearance + gait when matching returning person."""
    monkeypatch.setattr(lw.vector_db, "upsert", lambda *a, **kw: None)

    v_g1 = _unit(10, 4096)
    v_a1 = _unit(10, 512)

    sess = lw.LiveGaitSession(
        mode="any",
        fused_score_threshold=0.70,
        min_clean_frames=4,
        checkpoint_frames=5,
        embed_fn=lambda crops: (v_g1, None, len(crops)),
        app_embed_fn=lambda crops: v_a1,
    )
    sess._det_model = _FakeDetector(_walk_boxes(1, 5) + [([], [])] * 2 + _walk_boxes(2, 5))

    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    for _ in range(12):
        sess.process_frame(frame)

    st = sess.status()
    assert st["enrolled_count"] == 1
    assert st["events"][0]["returning"] is True
    assert st["events"][0]["appearance_similarity"] is not None


def test_two_people_same_frame_never_share_reid(monkeypatch):
    """In recognize/auto mode, two people in the same frame are both identified simultaneously and never share an ID."""
    monkeypatch.setattr(lw.vector_db, "upsert", lambda *a, **kw: None)

    same_vec = _unit(7, 4096)
    sess = lw.LiveGaitSession(
        mode="cloth_change",
        workflow="auto",
        gait_dist_threshold=0.90,
        min_clean_frames=4,
        checkpoint_frames=5,
        embed_fn=lambda crops: (same_vec, None, len(crops)),
    )
    script = [([[20 + i * 14, 20, 120 + i * 14, 260], [160 + i * 14, 20, 250 + i * 14, 260]], [1, 2]) for i in range(6)]
    sess._det_model = _FakeDetector(script)

    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    for _ in range(6):
        sess.process_frame(frame)

    st = sess.status()
    assert st["enrolled_count"] == 2
    assert len(st["events"]) == 2
    assert all(ev["returning"] is False for ev in st["events"])
    assert {ev["person_id"] for ev in st["events"]} == {1, 2}


def test_simultaneous_multi_person_recognition(monkeypatch):
    """Two previously enrolled people walking in the same frame are both recognized simultaneously."""
    monkeypatch.setattr(lw.vector_db, "upsert", lambda *a, **kw: None)

    v1 = _unit(41, 4096)
    v2 = _unit(42, 4096)
    calls = {"n": 0}

    def fake_embed(crops):
        # Track 1 gets v1, Track 2 gets v2
        v = v1 if calls["n"] == 0 else v2
        calls["n"] += 1
        return v, None, None, len(crops)

    sess = lw.LiveGaitSession(
        mode="cloth_change",
        workflow="recognize",
        gait_dist_threshold=0.50,
        min_clean_frames=4,
        checkpoint_frames=5,
        embed_fn=fake_embed,
    )
    sess._enrolled[1] = lw.EnrolledPerson(1, "Yash", gait_vecs=[v1])
    sess._enrolled[2] = lw.EnrolledPerson(2, "Panelist", gait_vecs=[v2])

    script = [([[20 + i * 14, 20, 120 + i * 14, 260], [160 + i * 14, 20, 250 + i * 14, 260]], [1, 2]) for i in range(6)]
    sess._det_model = _FakeDetector(script)

    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    for _ in range(6):
        sess.process_frame(frame)

    st = sess.status()
    assert len(st["events"]) == 2
    assert all(ev["returning"] is True for ev in st["events"])
    assert {ev["label"] for ev in st["events"]} == {"Yash", "Panelist"}


def test_custom_naming_and_rename_endpoint(monkeypatch):
    """Verify next_name pre-labeling and /api/webcam/rename update both enrolled roster and events."""
    monkeypatch.setattr(lw.vector_db, "upsert", lambda *a, **kw: None)

    v1 = _unit(11, 4096)
    sess = lw.LiveGaitSession(
        mode="cloth_change",
        min_clean_frames=4,
        checkpoint_frames=5,
        embed_fn=lambda crops: (v1, None, len(crops)),
    )
    sess.set_next_name("Yash")
    sess._det_model = _FakeDetector(_walk_boxes(1, 5))
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    for _ in range(5):
        sess.process_frame(frame)

    assert sess.status()["enrolled"][0]["label"] == "Yash"
    assert sess.status()["next_name"] is None

    monkeypatch.setattr(lw, "_SESSION", sess)
    client = TestClient(app)
    r = client.post("/api/webcam/rename?person_id=1&name=Panelist%20A")
    assert r.status_code == 200
    assert r.json()["enrolled"][0]["label"] == "Panelist A"
    assert "Panelist A" in r.json()["events"][0]["message"]


def test_partial_or_clipped_body_not_recorded(monkeypatch):
    """Persons clipped at the bottom/top/side edges must not trigger gait recording."""
    monkeypatch.setattr(lw.vector_db, "upsert", lambda *a, **kw: None)

    v1 = _unit(12, 4096)
    sess = lw.LiveGaitSession(
        mode="cloth_change",
        min_clean_frames=4,
        checkpoint_frames=5,
        embed_fn=lambda crops: (v1, None, len(crops)),
    )
    clipped_box = [[100, 40, 220, 298]]
    sess._det_model = _FakeDetector([(clipped_box, [1])] * 10)
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    for _ in range(10):
        sess.process_frame(frame)

    st = sess.status()
    assert st["recording"] is None
    assert st["enrolled_count"] == 0
    assert len(st["events"]) == 0


def test_standing_still_rejected_by_motion_gate(monkeypatch):
    """A person standing still without walking displacement must not be enrolled as gait."""
    monkeypatch.setattr(lw.vector_db, "upsert", lambda *a, **kw: None)

    v1 = _unit(15, 4096)
    sess = lw.LiveGaitSession(
        mode="cloth_change",
        min_clean_frames=4,
        checkpoint_frames=5,
        require_motion=True,
        embed_fn=lambda crops: (v1, None, len(crops)),
    )
    static_box = [[140, 20, 240, 260]]
    sess._det_model = _FakeDetector([(static_box, [1])] * 10)
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    for _ in range(10):
        sess.process_frame(frame)

    st = sess.status()
    assert st["enrolled_count"] == 0
    assert len(st["events"]) == 0


def test_enroll_and_recognize_workflow_with_unknown_visitor(monkeypatch):
    """Enroll mode enrolls named person and switches to recognize; strangers become Unknown Visitor."""
    monkeypatch.setattr(lw.vector_db, "upsert", lambda *a, **kw: None)

    v_yash = _unit(21, 4096)
    v_stranger = _unit(22, 4096)
    seq = [v_yash, v_stranger]
    idx = {"n": 0}

    def fake_embed(crops):
        v = seq[idx["n"]]
        idx["n"] += 1
        return v, None, len(crops)

    sess = lw.LiveGaitSession(
        mode="cloth_change",
        workflow="enroll",
        gait_dist_threshold=0.48,
        min_clean_frames=4,
        checkpoint_frames=5,
        lost_frames_trigger=2,
        embed_fn=fake_embed,
    )
    sess.set_next_name("Yash")
    script = _walk_boxes(1, 5) + [([], [])] * 2 + _walk_boxes(2, 5)
    sess._det_model = _FakeDetector(script)
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    for _ in range(len(script)):
        sess.process_frame(frame)

    st = sess.status()
    assert st["workflow"] == "recognize"
    assert st["enrolled_count"] == 1
    assert st["enrolled"][0]["label"] == "Yash"
    assert st["events"][0]["unknown"] is True
    assert st["events"][0]["label"] == "Unknown Visitor"


def test_calibration_and_workflow_endpoints(monkeypatch):
    """Verify /api/webcam/workflow and /api/webcam/calibrate endpoints."""
    sess = lw.LiveGaitSession(mode="cloth_change")
    sess._enrolled[1] = lw.EnrolledPerson(1, "A", gait_vecs=[_unit(1, 4096)])
    sess._enrolled[2] = lw.EnrolledPerson(2, "B", gait_vecs=[_unit(2, 4096)])
    monkeypatch.setattr(lw, "_SESSION", sess)

    client = TestClient(app)
    r = client.post("/api/webcam/workflow?workflow=recognize")
    assert r.status_code == 200
    assert r.json()["workflow"] == "recognize"

    r = client.post("/api/webcam/calibrate")
    assert r.status_code == 200
    data = r.json()
    assert data["calibrated"] is True
    assert 0.25 <= data["gait_dist_threshold"] <= 0.85


def test_flip_invariance_and_margin_rejection(monkeypatch):
    """Verify flipped gait vector matches opposite walking direction and close ties are rejected as Unknown."""
    monkeypatch.setattr(lw.vector_db, "upsert", lambda *a, **kw: None)

    v_lr = _unit(30, 4096)
    v_rl = _unit(31, 4096)  # Opposite direction vector
    sess = lw.LiveGaitSession(
        mode="cloth_change",
        workflow="recognize",
        gait_dist_threshold=0.50,
        embed_fn=lambda crops: (v_rl, v_lr, None, len(crops)),
    )
    # Enroll Person #1 with L->R (v_lr) and its H-flip (v_rl)
    sess._enrolled[1] = lw.EnrolledPerson(1, "Yash", gait_vecs=[v_lr, v_rl])
    sess._enrolled[2] = lw.EnrolledPerson(2, "Other", gait_vecs=[_unit(32, 4096)])

    # Returning walker walking R->L (v_rl) matches Yash via flip vector
    ev = sess._match_or_enroll(10, v_rl, None, None, 20)
    assert ev["returning"] is True
    assert ev["person_id"] == 1

    # Ambiguous walker equidistant (~0.40) from two enrolled people must be rejected as Unknown
    v_mid = (v_lr + _unit(32, 4096))
    v_mid = v_mid / np.linalg.norm(v_mid)
    sess2 = lw.LiveGaitSession(mode="cloth_change", workflow="recognize", gait_dist_threshold=0.90)
    sess2._enrolled[1] = lw.EnrolledPerson(1, "A", gait_vecs=[v_lr])
    sess2._enrolled[2] = lw.EnrolledPerson(2, "B", gait_vecs=[_unit(32, 4096)])
    ev2 = sess2._match_or_enroll(11, v_mid, None, None, 20)
    assert ev2["unknown"] is True


def test_three_person_hungarian_reconcile(monkeypatch):
    """Verify global Hungarian assignment resolves 3 simultaneous people without greedy ID stealing."""
    monkeypatch.setattr(lw.vector_db, "upsert", lambda *a, **kw: None)

    v1, v2, v3 = _unit(51, 4096), _unit(52, 4096), _unit(53, 4096)
    sess = lw.LiveGaitSession(mode="cloth_change", workflow="recognize", gait_dist_threshold=0.70)
    sess._enrolled[1] = lw.EnrolledPerson(1, "Person 1", gait_vecs=[v1])
    sess._enrolled[2] = lw.EnrolledPerson(2, "Person 2", gait_vecs=[v2])
    sess._enrolled[3] = lw.EnrolledPerson(3, "Person 3", gait_vecs=[v3])

    # Track 102 is exact Person 1 (0.0); Track 101 is closer to Person 2 (0.52) than Person 1 (0.65),
    # but Track 101 was greedily assigned Person 1 earlier.
    b101 = lw.TrackBuffer(track_id=101, last_seen_frame=10, gait_vec=(0.8 * v1 + v2))
    b101.gait_vec /= np.linalg.norm(b101.gait_vec)
    b101.assigned_person_id = 1  # Greedy mistake!

    b102 = lw.TrackBuffer(track_id=102, last_seen_frame=10, gait_vec=v1)
    b102.assigned_person_id = None

    b103 = lw.TrackBuffer(track_id=103, last_seen_frame=10, gait_vec=v3)
    b103.assigned_person_id = 3

    sess._frame_idx = 10
    sess._buffers = {101: b101, 102: b102, 103: b103}
    sess._reconcile_assignments()

    assert b102.assigned_person_id == 1
    assert b101.assigned_person_id == 2
    assert b103.assigned_person_id == 3
