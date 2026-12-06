"""Browser-playable copies of source recordings (outputs/web_videos/).

Browsers play H.264 in MP4. MEVA recordings are H.264 in .avi, so a stream copy into .mp4 is enough (< 1 s). AI City /
CityFlow recordings are MPEG-4 Part 2 (Xvid-style) and must be re-encoded. Every CityFlow file is called vdo.avi, so
the cache name carries a hash of the full path (the old name-only cache made all 65 AICITY cameras share one file).

    python -m src.common.webvideo --dataset aicity      # convert every source of a dataset ahead of time
"""
import argparse, hashlib, re, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("outputs/web_videos")
_STAMP = re.compile(r"20\d\d-\d\d-\d\d\.\d\d-\d\d-\d\d")


def _bin(name):
    b = shutil.which(name)
    if b:
        return b
    for p in (f"/home/vansh.122433/.conda/envs/cctv/bin/{name}", f"/usr/bin/{name}", f"/usr/local/bin/{name}"):
        if Path(p).exists():
            return p
    return None


def codec(path):
    probe = _bin("ffprobe")
    if not probe:
        return None
    r = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return (r.stdout or "").strip() or None


def cache_path(path):
    path = Path(path)
    return OUT / f"{path.stem}_{hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:10]}.mp4"


def ensure(path, timeout=900):
    """Path of a browser-playable MP4 for `path` (the file itself when it already is one, else a cached copy)."""
    path = Path(path)
    if path.suffix.lower() == ".mp4":
        return path
    out = cache_path(path)
    if out.exists() and out.stat().st_size > 0:
        return out
    legacy = OUT / (path.stem + ".mp4")               # earlier name-only cache: only safe for unique MEVA names
    if _STAMP.search(path.stem) and legacy.exists() and legacy.stat().st_size > 0:
        return legacy
    ff = _bin("ffmpeg")
    if not ff:
        return path
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp4")
    import time
    if tmp.exists() and time.time() - tmp.stat().st_mtime < 120:
        return path                                    # another process is converting it right now; do not clobber
    if codec(path) == "h264":
        enc = ["-c", "copy"]
    else:
        enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-an"]
    try:
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(path), *enc, "-movflags", "+faststart", str(tmp)],
                       check=True, timeout=timeout)
        tmp.replace(out)
        return out
    except Exception as e:
        print(f"[web video] could not convert {path}: {e}", flush=True)
        tmp.unlink(missing_ok=True)
        return path


def main(a):
    from src.index.sql_db import connect
    srcs = [r[0] for r in connect().execute(
        "SELECT DISTINCT source FROM chunks WHERE coalesce(dataset, 'meva')=? AND source IS NOT NULL", (a.dataset,))]
    srcs = [s for s in srcs if Path(s).exists()]
    print(f"{len(srcs)} {a.dataset} recordings", flush=True)

    def one(s):
        out = ensure(s)
        return s, out, codec(out)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (s, out, c) in enumerate(ex.map(one, srcs), 1):
            print(f"  {i}/{len(srcs)} {Path(s).parent.name}/{Path(s).name} -> {Path(out).name} ({c})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--workers", type=int, default=6)
    main(ap.parse_args())
