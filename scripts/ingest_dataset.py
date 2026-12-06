#!/usr/bin/env python3
"""Add a new dataset to the index: chunk the videos, detect and track people / vehicles, embed them, and tag every
chunk with the dataset name so searches on that dataset only return its own footage.

  python scripts/ingest_dataset.py --src /path/to/videos --dataset cityflow --kind vehicle
  python scripts/ingest_dataset.py --src /path/to/cctv --dataset campus --camera-prefix campus.c01 --kind all
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.index.sql_db import connect


def run_ingest(src_path: str, dataset_name: str, camera_prefix: str = None, kind: str = "all", limit: int = 1000):
    t0 = time.time()
    db = connect()
    print(f"Ingesting {src_path} as dataset '{dataset_name}' "
          f"(camera: {camera_prefix or 'from folder/file name'}, kind: {kind})")
    src = Path(src_path)
    if not src.exists():
        sys.exit(f"Source path does not exist: {src}")

    print("\n[1/3] chunking and motion gate")
    from src.ingest import chunk
    chunk.main(str(src), camera=camera_prefix, dataset=dataset_name)
    n_chunks = db.execute("SELECT count(*) FROM chunks WHERE dataset=?", (dataset_name,)).fetchone()[0]
    print(f"{n_chunks} chunks in dataset '{dataset_name}'")

    kinds = ["person", "vehicle"] if kind == "all" else [kind]
    print("\n[2/3] detection and tracking")
    from src.person import detect_track
    for k in kinds:
        detect_track.main(kind=k, limit=limit)

    print("\n[3/3] CLIP embeddings and attributes")
    from src.person import embed
    for k in kinds:
        embed.main(kind=k, limit=limit)
    if "vehicle" in kinds and Path("models/finetuned/vehicle/clip_vehicle.pt").exists():
        try:
            from src.vehicle import embed_ft
            embed_ft.main()
        except Exception as e:
            print("fine-tuned vehicle embedding (vehicle_ft) skipped:", e)

    tracks = dict(db.execute("SELECT t.kind, count(*) FROM tracks t JOIN chunks c ON c.id=t.chunk_id "
                             "WHERE c.dataset=? GROUP BY t.kind", (dataset_name,)).fetchall())
    cams = [r[0] for r in db.execute("SELECT distinct camera FROM chunks WHERE dataset=? AND camera IS NOT NULL",
                                     (dataset_name,)).fetchall()]
    print(f"\nDone in {round(time.time() - t0, 1)} s. Dataset '{dataset_name}': {len(cams)} cameras "
          f"({', '.join(cams[:6])}{'...' if len(cams) > 6 else ''}), tracks {tracks}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest video files or camera folders into the index")
    parser.add_argument("--src", required=True, help="video file or folder of videos")
    parser.add_argument("--dataset", required=True, help="dataset tag (e.g. cityflow, campus, parking)")
    parser.add_argument("--camera-prefix", default=None, help="camera name or prefix")
    parser.add_argument("--kind", choices=["person", "vehicle", "all"], default="all")
    parser.add_argument("--limit", type=int, default=2000, help="maximum number of chunks to track in this pass")
    a = parser.parse_args()
    run_ingest(a.src, a.dataset, a.camera_prefix, a.kind, a.limit)
