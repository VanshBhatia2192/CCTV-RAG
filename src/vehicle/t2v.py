"""Text-to-vehicle CLIP: the same model helpers as src/person/t2p.py, plus the training rows built from our own
captioned vehicle tracks (one middle crop per track, 80/10/10 random split)."""
import random, sqlite3
from pathlib import Path
from src.common.config import PATHS
from src.person.t2p import NAME, MEAN, STD, load, prep, img_feat, txt_feat, metrics, evaluate  # noqa: F401


def load_vehicles(db_path=None, seed=42):
    db_path = Path(db_path or PATHS["sqlite"]).resolve()
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro&nolock=1", uri=True)
    except Exception:
        con = sqlite3.connect(str(db_path), timeout=60)
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT id, crops_dir, caption, attrs_json FROM tracks WHERE kind='vehicle' AND caption IS NOT NULL").fetchall()
    con.close()
    out = []
    for r in rows:
        files = sorted(Path(r["crops_dir"]).glob("*.jpg"))
        if not files:
            continue
        cap = r["caption"].strip()
        if cap:
            out.append({"id": r["id"], "path": str(files[len(files) // 2]), "caps": [cap]})   # middle crop
    random.Random(seed).shuffle(out)
    n_tr, n_va = int(len(out) * 0.8), int(len(out) * 0.1)
    for i, item in enumerate(out):
        item["split"] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
    return out
