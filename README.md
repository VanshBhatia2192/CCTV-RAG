# CCTV Search: Multi-Modal Video Intelligence & Clothing-Invariant Surveillance Retrieval

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Database-dc2626.svg)](https://qdrant.tech/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00ffff.svg)](https://github.com/ultralytics/ultralytics)

An end-to-end, scaled AI surveillance platform for natural language search across **People**, **Vehicles**, and **Incidents**, coupled with **Clothing-Invariant Cross-Camera Person Re-Identification (Re-ID)** combining fine-tuned appearance embeddings and silhouette gait biometrics.

---

## 📌 Overview

Traditional CCTV surveillance search requires security personnel to manually review hours of footage or relies on brittle keyword tagging. Furthermore, conventional visual Person Re-ID systems break down when suspects change their clothes across different cameras or days.

This platform solves these core challenges through a multi-stage architecture:
1. **Motion-Gated Video Ingestion**: Optical flow motion scoring filters out static camera footage (reducing compute by ~58%).
2. **Object Detection & Multi-Object Tracking**: YOLOv8 and ByteTrack detect and associate tracklets across time.
3. **Dense Vision-Language Understanding**: Qwen2.5-VL generates detailed natural language captions and extracts structured attributes (clothing colors, vehicle types, maneuvers, kinematics).
4. **Domain-Adapted Contrastive Search**: Fine-tuned CLIP ViT-B/32 models bridge the surveillance domain gap, lifting Text-to-Person Rank-1 retrieval from $8.25\%$ to **$50.70\%$**.
5. **Clothing-Invariant Gait Recognition**: Fine-tuned DeepGaitV2 models extract $4,096$-dimensional gait representations from YOLOv8-seg silhouettes, beating appearance models by nearly **$4\times$** on cloth-changing Re-ID benchmarks.
6. **Sub-Second Multi-Modal Search**: Reciprocal Rank Fusion (RRF) combines dense visual vectors, dense text vectors, and BM25 sparse search with kinematic/attribute boosting in **$<100\text{ ms}$**.
7. **Full-Stack Application**: FastAPI backend and single-page web application featuring HTTP 206 chunk-relative video playback and interactive cross-camera Re-ID exploration (people and vehicles).
8. **Separate Datasets**: Three footage collections are indexed: MEVA (campus CCTV), AICITY (CityFlow traffic cameras) and CAMPUS (UCLA multi-view). With a dataset selected, search and re-ID only ever return footage from that dataset.
9. **Live Webcam Gait Demo**: Enrolls people walking past a webcam and recognises them again by gait (and optionally appearance), with several people matched at once.

---

## 🏗️ Architecture

```
 ┌────────────────────────────────────────────────────────────────────────┐
 │                      RAW CCTV VIDEO (400+ Videos)                      │
 └───────────────────────────────────┬────────────────────────────────────┘
                                     │
                     [ 10-Second Non-Overlapping Chunks ]
                                     │
                     [ Motion Gate: p10/p50/p90 Filter ]
                                     │
               ┌─────────────────────┴─────────────────────┐
               ▼                                           ▼
      [ YOLOv8 + ByteTrack ]                     [ Temporal Windows ]
         (Person & Vehicle)                          (Incidents)
               │                                           │
       ┌───────┴───────┐                                   │
       ▼               ▼                                   ▼
 [ Person Crops ] [ Vehicle Crops ]               [ Incident Windows ]
       │               │                                   │
 ┌─────┼───────────────┼───────────────────────────────────┼──────────────┐
 │     ▼               ▼                                   ▼              │
 │  Qwen2.5-VL     Qwen2.5-VL                         Qwen2.5-VL          │
 │  (Captions)     (Captions)                         (Captions)          │
 │     │               │                                   │              │
 │     ▼               ▼                                   ▼              │
 │ Fine-Tuned CLIP  Fine-Tuned CLIP                     X-CLIP            │
 │ (clip_t2p.pt)  (clip_vehicle.pt)                  (Incident Emb)       │
 │     │               │                                   │              │
 │     ▼               │                                   │              │
 │ YOLOv8-Seg +        │                                   │              │
 │ DeepGaitV2 (Gait)   │                                   │              │
 └─────┼───────────────┼───────────────────────────────────┼──────────────┘
       │               │                                   │
       └───────────────┼───────────────────────────────────┘
                       ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │                         STORAGE LAYER                                  │
 │   • SQLite (WAL): Tracks, Coordinates, Attributes, Kinematics          │
 │   • Qdrant (Vector DB): person_ft, person_gait, vehicle_ft, incident   │
 └─────────────────────┬──────────────────────────────────────────────────┘
                       ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │                     HYBRID RETRIEVAL ENGINE                            │
 │   • Dense Visual + Dense Text + BM25 Lexical                           │
 │   • Weighted Reciprocal Rank Fusion (RRF)                              │
 │   • Kinematic Speed Gating & Attribute Rule Boosting                   │
 └─────────────────────┬──────────────────────────────────────────────────┘
                       ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │                      APPLICATION LAYER                                 │
 │   • FastAPI REST APIs: /api/ask, /api/search, /api/reid,               │
 │     /api/reid/vehicle, /api/track/{id}/boxes, /api/clip, /api/webcam/* │
 │   • Video Streaming: HTTP Range (206 Partial Content)                  │
 │   • Web UI: Search, Cross-Camera Re-ID Explorer, Live Webcam Gait Demo │
 └────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Benchmark & Evaluation Results

### 1. Text-to-Person Retrieval (RSTPReid Test Set)
Evaluated across 2,000 test query descriptions against the person gallery:

| Model | Rank-1 (R@1) | Rank-5 (R@5) | Rank-10 (R@10) | mAP |
| :--- | :---: | :---: | :---: | :---: |
| **Zero-Shot Baseline (OpenAI CLIP ViT-B/32)** | 8.25% | 21.45% | 32.80% | 6.83% |
| **Fine-Tuned Model (`clip_t2p.pt`)** | **50.70%** | **77.00%** | **86.25%** | **40.56%** |
| **Relative Gain** | **+514.5% (6.1x)** | **+259.0% (3.6x)** | **+163.0% (2.6x)** | **+493.8% (5.9x)** |

### 2. Scaled Gallery Benchmark (13,686 Uncurated Tracks)
Evaluated on 300 natural language pseudo-queries over the full scaled 13,686-track surveillance gallery:

| Search Mode | R@1 | R@5 | R@10 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| **Visual Zero-Shot** | 0.67% | 3.33% | 5.00% | 0.0225 |
| **Visual Fine-Tuned (`visual_ft`)** | **1.00%** | **7.33%** | **14.33%** | **0.0535** |
| **Improvement** | **1.5x** | **2.2x** | **2.9x** | **2.4x** |

### 3. Cross-Camera Re-ID & Gait Fusion (MEVID Paired Benchmark)

#### A. Standard Cross-Camera Setup (`all`)
| Method | Rank-1 | Rank-5 | Rank-10 | mAP |
| :--- | :---: | :---: | :---: | :---: |
| Zero-Shot Appearance (`app_zs`) | 10.9% | 24.9% | 35.2% | 4.3% |
| Fine-Tuned Appearance (`app_ft`) | 44.7% | 60.8% | 69.6% | 15.9% |
| Fine-Tuned Gait Alone (`deepgaitv2_gait3d_ft`) | 22.2% | 39.9% | 48.5% | 9.2% |
| **Fused Appearance + Gait** | **46.1%** | **68.6%** | **74.1%** | **17.4%** |

#### B. Cloth-Changing Challenge (`cc` - Person changed clothes between cameras)
| Method | Rank-1 | Rank-5 | Rank-10 | mAP |
| :--- | :---: | :---: | :---: | :---: |
| Fine-Tuned Appearance (`app_ft`) | 1.5% | 6.1% | 10.7% | 2.8% |
| **Fine-Tuned Gait Alone (`deepgaitv2_gait3d_ft`)** | **5.7%** | **13.4%** | **19.5%** | **4.2%** |

> **Key Insight**: Under clothing changes, appearance features degrade to near-chance ($1.5\%$). Gait recognition maintains identity invariance, yielding **$3.8\times$ higher Rank-1 accuracy**.

### 4. End-to-End Activity Search (Multi-Modal Hybrid Fusion)
| Modality / Mode | Rank-1 | Rank-5 | Rank-10 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| **Person: Visual Only** | 11.11% | 22.22% | 27.78% | 0.1811 |
| **Person: Hybrid Fine-Tuned (`hybrid_ft`)** | **16.67%** | **30.56%** | **44.44%** | **0.2456** |
| **Incident: Visual Only (X-CLIP)** | 5.56% | 22.22% | 41.67% | 0.1594 |
| **Incident: Hybrid Fused** | **16.67%** | **50.00%** | **72.22%** | **0.3276** |

### 5. System Latency
- **Direct Multi-Modal Search**: **$96.3\text{ ms}$** median latency.
- **LLM Query Decomposed Search**: **$306.5\text{ ms}$** median latency.

### 6. Video Super-Resolution (BasicVSR++ 4x, fine-tuned on MEVA)
Evaluated on 14 clips from two held-out cameras (`bus.G509`, `school.G424`) never seen in training. Inputs are 4x downscaled MEVA frames with blur, noise and H.264 compression (CRF 23-35); targets are the frames at 960 px.

| Method | PSNR (dB) | SSIM |
| :--- | :---: | :---: |
| Bicubic upscaling | 21.60 | 0.534 |
| Pretrained BasicVSR++ (REDS4) | 20.27 | 0.502 |
| **Fine-tuned on MEVA (`basicvsrpp_meva.pth`)** | **22.40** | **0.586** |
| **Gain vs pretrained** | **+2.14** | **+0.084** |

Run v1: 30k iterations, batch 8 x 15 frames x 64 px, lr 2e-5 (cosine), 220 training clips (11k frames) from 25 cameras, ~7 h on one shared H100; best checkpoint at 15k. Reports in `outputs/reports/sr_eval_v1.json` / `sr_train_v1.json`, figures in `outputs/figures/sr_v1/`.

**v2** continues from v1 with 2.4x more data (528 clips / 26k frames from 22 cameras), longer clips (20 frames, 80 px crops), EMA weights and a lower lr (1e-5), 20k iterations (~8 h on one shared H100; best EMA checkpoint at 12.5k). It is evaluated on a larger test set (30 clips, same two held-out cameras), so its numbers are not directly comparable with the v1 table above; all rows below are on that same 30-clip set. "+ flip TTA" averages 8 flipped/transposed passes at inference (8x slower).

| Method (30-clip test set) | PSNR (dB) | SSIM |
| :--- | :---: | :---: |
| Bicubic upscaling | 21.12 | 0.508 |
| Pretrained BasicVSR++ (REDS4) | 19.67 | 0.473 |
| v1 | 21.85 | 0.556 |
| v1 + flip TTA | 21.97 | 0.559 |
| v2 (`models/finetuned/sr_v2/basicvsrpp_meva.pth`) | 21.88 | 0.558 |
| **v2 + flip TTA** | **22.03** | **0.562** |

v2 beats v1 only slightly (+0.03 dB PSNR, +0.002 SSIM; on the bus camera v2 alone is level with v1), so the extra data and longer clips gave little; the flip ensemble adds a further ~+0.14 dB. Best overall: v2 + flip TTA, +2.35 dB over the pretrained model and +0.91 dB over bicubic. Reports in `outputs/reports/sr_eval_v2.json` / `sr_train_v2.json`, figures in `outputs/figures/sr_v2/`.

### 7. Vehicle Re-Identification Across Cameras (CityFlow ground truth)
The indexed AICITY vehicle tracks were matched to the official CityFlow MTMC ground truth (global vehicle IDs across
cameras, IoU ≥ 0.5): 3,756 labelled tracks, 3,637 queries whose vehicle appears on another camera. S02 is the scene
held out from the fine-tuned vehicle model's training, so it is the clean test (`eval/vehicle/eval_reid_cityflow.py`).

| Re-tracking (`/api/reid/vehicle`) | S02 R@1 | S02 R@5 | S02 mAP | Other scenes R@1 | Latency |
|---|---|---|---|---|---|
| Before: road-topology + colour gates, per-camera collapsing | 0.0 | 0.0 | 0.4 | 1.5 | 3.0 s |
| Appearance only (fine-tuned CLIP), whole gallery | 22.8 | 46.8 | 20.1 | 37.1 | – |
| **Now: appearance among vehicles seen within ±60 s (synchronised clock)** | **52.5** | **83.7** | **58.0** | **49.3** | **0.5 s** |
| Now + colour gate | 41.4 | 63.1 | 41.6 | 42.0 | 0.5 s |

The topology gate compared unsynchronised times and knew 10 of 46 cameras; the colour gate (noisy colours) and a
vehicle-type gate both lowered accuracy, and keeping one track per camera per 3 minutes dropped correct matches.
`src/index/clock.py` puts footage on one clock (MEVA file timestamps; CityFlow scene + `cam_timestamp` offsets); the
±60 s window was the best of 20–600 s. Footage without a shared clock is ranked by appearance only. Report:
`outputs/reports/eval_vehicle_reid_cityflow.json`.

---

## 📁 Repository Structure

```
cctv-search/
├── app/                        # FastAPI Web Serving Layer
│   ├── main.py                 # REST API (/api/ask, /api/search, /api/reid, /api/reid/vehicle, /api/clip, /api/webcam/*)
│   └── static/
│       └── index.html          # Single-page search, Re-ID and webcam demo interface
├── configs/                    # Pipeline & model configuration
│   ├── fusion.json             # Tuned RRF fusion weights (visual, text, lexical)
│   ├── models.yaml             # Model paths & hyperparameter configs
│   ├── paths.yaml              # Database and storage paths
│   └── pipeline.yaml           # Chunking, ingestion and super-resolution parameters
├── eval/                       # Evaluation & Benchmark Harnesses
│   ├── captions/               # v1 vs v2 caption benchmark
│   ├── e2e/                    # End-to-end activity retrieval & fusion tuning
│   ├── gait/                   # MEVID / CAMPUS person re-ID and gait fusion scoring
│   ├── person/                 # RSTPReid & pseudo-query evaluation
│   ├── search/                 # Dataset isolation check, before/after query comparison, vector store comparison
│   ├── sr/                     # Super-resolution evaluation and figures
│   ├── vehicle/                # CityFlow vehicle re-ID evaluation
│   └── latency_scaled.py       # Latency benchmarking suite
├── scripts/                    # Cluster & operational scripts
│   ├── hpc/                    # PBS jobs: GPU demo, dataset ingest, v2 captions, SR training, search comparison
│   ├── ingest_dataset.py       # Add a folder of videos as a new dataset
│   ├── run_demo.sh             # Start Qdrant and the FastAPI web server
│   ├── job_*.sh, *.pbs         # Training, indexing and evaluation jobs
│   └── sync_up.sh / sync_down.sh
├── src/                        # Core Python Package
│   ├── captions/               # VLM captioning (v2.py) & hybrid RRF search engine (hybrid.py, text_index.py)
│   ├── common/                 # Shared utilities (CLIP, video IO, kinematics)
│   ├── gait/                   # Silhouettes, DeepGaitV2 (og.py), person re-ID (reid.py), live webcam demo (live_webcam.py)
│   ├── incident/               # Temporal incident windowing & X-CLIP encoding
│   ├── index/                  # SQLite + Qdrant connectors, dataset separation (datasets.py), synchronised clock (clock.py)
│   ├── ingest/                 # Video chunking & motion gate filtering
│   ├── person/                 # Person detection, tracking & CLIP embedding
│   ├── query/                  # Query planner, per-requirement scoring, VLM verification, de-duplication
│   ├── scale/                  # Batch embedding & cluster scaling utilities
│   ├── sr/                     # BasicVSR++ super-resolution (model + enhance)
│   └── vehicle/                # Vehicle re-ID (reid.py), fine-tuned embeddings (embed_ft.py)
├── training/                   # Model Training Modules
│   ├── clip_finetune.py        # Shared CLIP InfoNCE fine-tuning loop
│   ├── person/                 # Text-to-Person training
│   ├── vehicle/                # Text-to-Vehicle and vehicle re-ID fine-tuning (CityFlow)
│   ├── gait/                   # DeepGaitV2 fine-tuning
│   └── sr/                     # MEVA training pairs & BasicVSR++ fine-tuning
├── tests/                      # pytest suite
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.11+
- CUDA 11.8+ or 12.x compatible GPU (for training and VLM captioning)
- Qdrant Vector Database (`bin/qdrant` or Docker container)

### 2. Environment Setup
```bash
# Clone the repository
git clone https://github.com/VanshBhatia2192/CCTV-RAG.git
cd CCTV-RAG

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Running the Interactive Demo
To run the pre-built demo locally (or over an SSH tunnel from a cluster):

```bash
# Start Qdrant and the FastAPI web service
bash scripts/run_demo.sh
```

If running on a remote server, create an SSH tunnel from your local machine:
```bash
ssh -L 8000:localhost:8000 user@server_ip
```
Then open [`http://localhost:8000`](http://localhost:8000) in your browser.

On the cluster the login node has no GPU, so the LLM query planner and VLM verification are slow there. To run the
demo on a GPU node instead (Qdrant from `run_demo.sh` must be up on mgmt01):
```bash
bash scripts/hpc/submit.sh scripts/hpc/demo_gpu.pbs        # PBS picks a node; the job takes the least busy GPU and a free port
bash scripts/hpc/demo_url.sh                                # waits until the app answers, prints the tunnel command
ssh -N -L 8000:<gpu-node>:<port> hpc                        # on your laptop (exact line printed above)
```
`SR_HOST=gpu01` pins a node, `NEED_MB` sets the minimum free GPU memory (default 24000), stop with `qdel <jobid>`.

### 4. Live Webcam Gait Demo
The **Live Gait** button in the UI opens the live demo (`src/gait/live_webcam.py`, routes under `/api/webcam/*`). It
uses the camera of the machine running the app, so run the app locally for it. People are tracked with YOLOv8, their
walking crops become silhouettes and a DeepGaitV2 gait vector (plus a CLIP appearance vector in `any` mode), and
several people in view are matched to enrolled people at once (Hungarian assignment). Modes: `cloth_change` (gait
only) and `any` (appearance + gait). Workflows: `auto` (enroll unknown, recognise known), `enroll`, `recognize`.
Enrolled people are stored under their own `webcam_live` dataset, apart from the indexed footage. On Intel machines
`pip install openvino` speeds up detection and segmentation; without it the PyTorch models are used.

---

## 🧠 Context-Aware Search (`/api/ask`)

Plain hybrid matching treats a query as a bag of words, so `red bluewhale` returned anything red. The Ask endpoint
now understands the query before searching (`src/query/contextual.py`):

1. **Plan** (`src/query/plan.py`): the query becomes separate requirements, time filters ("after 5pm",
   "between 4 and 5 pm on march 7", "in the morning", from the recording time in MEVA file names) and implied
   concepts ("cop" -> uniform, "delivery guy" -> package, "cyclist" -> bicycle, "old woman" -> elderly + woman); e.g. `red bluewhale` ->
   text `"bluewhale"` (required) + color `red` on `bluewhale`; `woman in a black coat without a bag` -> black coat,
   *not* bag. Unknown words are treated as names/brands/visible text, typos of domain words are fixed
   (`persn in a blu hoodie`), camera names become filters. Rules run in milliseconds; the "LLM Query Planner"
   toggle fills the same schema with the parser LLM.
2. **Retrieve**: the existing RRF hybrid search, plus captions that contain rare named terms and captions that
   already satisfy every requirement, so exact matches outside the embedding top-k are not missed.
3. **Score each requirement** (`src/query/constraints.py`): a result is a *full* match only if it satisfies every
   required part (colors must sit on the named garment/vehicle); others are labelled *partial* with what is
   missing, negations are excluded. A required term no caption mentions is reported instead of silently ignored.
4. **Verify** (optional, "VLM Verify" toggle, needs a GPU; `src/query/verify.py`): Qwen2.5-VL answers one yes/no
   question per requirement for the top results; any "no" rejects the result.

The response carries `understood`, `notice` and per-result `match` / `matched` / `missing`, which the UI shows.
`strict=true` returns full or verified matches only. Before/after comparison on a fixed query list:

```bash
DEMO_DB=/tmp/meta_demo_$USER.db QDRANT_URL=http://localhost:6335 python -m eval.search.compare_queries   # CPU, rules planner
bash scripts/hpc/submit.sh scripts/hpc/search_compare.pbs                                              # GPU: rules, LLM, VLM verify
```

---

## 🔍 Core Workflows

### 1. Video Ingestion & Motion Gating
Split raw CCTV footage into 10-second chunks and filter out static/idle footage:
```bash
python -m src.ingest.chunk /path/to/surveillance_video.mp4
```

**Adding a whole dataset on the cluster.** The AI City (CityFlow) footage was added this way (65 videos, about
3.6 h: 11,629 vehicles, 303 people, 2,245 scenes, tagged `dataset=aicity`, cameras named by CityFlow id such as
`c041`). The chain backs up `meta.db` and snapshots the Qdrant collections first, then ingests, captions with v2 and
rebuilds the text index; every step only picks up unfinished work, so a failed stage can be resubmitted:
```bash
bash scripts/hpc/ingest_aicity.sh      # ingest -> 4 v2 caption jobs -> import, chained with PBS dependencies
```
The dataset filter in the UI scopes every retrieval channel (visual, caption text, BM25) to that dataset's ids.

**Dataset separation.** Every chunk carries a dataset tag (`meva`, `aicity`, `campus`, ...). With a dataset
selected, search returns only that dataset's footage, and person / vehicle re-ID never match across datasets
(`src/index/datasets.py`). After changing any retrieval code, check it still holds:
```bash
QDRANT_URL=http://localhost:6335 python -m eval.search.check_dataset_isolation
```

A folder of videos can also be added directly:
```bash
python scripts/ingest_dataset.py --src /path/to/videos --dataset parking --kind all
```

Any other dataset goes in the same way with a list of recordings and camera names (unique across scenes):
```bash
# one line per recording: "<video path><TAB><camera name>"
bash scripts/hpc/ingest_dataset.sh campus outputs/ingest_lists/campus.tsv
```
If a folder's recordings are synchronised, a `cam_offsets.txt` in it (`<file stem> <offset seconds>` per line) gives
them one clock, so cross-camera re-ID can compare times (`src/index/clock.py`). The UCLA CAMPUS multi-view set
(4 scenes × 4 synchronised 1080p cameras, ~46 min) was added this way in about 25 minutes: 2,092 people, 722
vehicles, 449 scenes. Person re-ID scored against its cross-view identity labels (`eval/gait/eval_reid_campus.py`,
1,919 labelled tracks): R@1 81.7, R@5 93.0, mAP 51.0. A time window hurts people (mAP 42.5 at ±60 s, 6.6 at
0 s: they linger for minutes), so unlike vehicle re-ID, person re-ID uses none.

**Vector store.** Qdrant stays. ResonanceDB was evaluated as a replacement (`src/index/resonance.py`,
`scripts/resonance_sync.py`, `eval/search/compare_backends.py`; enable with `VECTOR_BACKEND=resonance`). On our
real-valued embeddings it ranks exactly like cosine: identical MEVID re-ID scores (app_ft R1 44.7 / mAP 15.8 on both)
and the same top 10 as Qdrant on 200 live `person_ft` queries. It was 38× slower (147 ms vs 3.9 ms per query), has
no payload filters, stores fixed 1536-value patterns, and its licence allows non-commercial use only.

### 2. Multi-Target Tracking
Detect and track persons and vehicles with YOLOv8 + ByteTrack:
```bash
python -m src.person.detect_track --kind person
python -m src.person.detect_track --kind vehicle
```

### 3. VLM Captioning (v2: structured, high-resolution)
`src/captions/v2.py` re-crops the 4 best frames of every track from the source video (largest box not cut by the
frame edge, padded, enlarged to ~448 px; CCTV crops are ~100 px high, which gave the VLM only a dozen visual tokens),
and gives scene windows 8 frames at up to 768 px. Qwen2.5-VL-7B fills a JSON schema (each garment's color and type,
bag, carried items, exact visible text, vehicle make/type/features, scene events), and a consistent sentence is built
from it. Runs on vLLM (`~/envs/vllm`, ~17 tracks/s on one H100) or HuggingFace:
```bash
for k in person vehicle window; do qsub -v MODE=caption,BACKEND=vllm,KIND=$k scripts/hpc/captions_v2.pbs; done
QDRANT_URL=http://localhost:6335 python -m src.captions.v2_import          # into SQLite (+ text index); --revert undoes
qsub -v MODE=bench,BACKEND=vllm,ARGS="--n 600" scripts/hpc/captions_v2.pbs  # v1 vs v2 benchmark
```
Caption benchmark (human descriptions retrieving the right item through the captions, same text search as the app;
`outputs/reports/caption_bench.json`):

| Set | Metric | v1 | v2 |
|---|---|---|---|
| RSTPReid people (600, crops shrunk to 100 px) | R@1 / R@5 / mAP | 11.0 / 26.5 / 10.6 | **16.0 / 36.0 / 14.0** |
| CityFlow-NL vehicles (284 tracks) | R@1 / R@5 / mAP | 5.9 / 17.0 / 12.6 | **6.0 / 20.2 / 13.5** |
| MEVA activities (176 scene windows, 35 classes) | R@1 / MRR | 25.7 / 0.37 | **31.4 / 0.42** |

On the full index (all 11,338 scene windows as distractors, 36 classes) old and new scene captions are about level
(MRR 0.138 vs 0.128) and good at different activities, so scenes are indexed as **v1 sentence + v2 description**:
R@1 8.6% → **11.1%**, R@5 20.0% → **27.8%**, MRR 0.138 → **0.173** (`outputs/reports/eval_activities_v2.json`;
the older 25% R@1 in `eval_activities.json` was measured when the index held only the labelled clips).
v2 captions are live in the index (13,680 people, 11,930 vehicles, 11,327 scenes; old ones kept in `caption_v1`,
backup `meta.db.bak-v1`).

The old free-text captioner (`src/captions/caption_tracks.py`, `caption_windows.py`) is kept for reference.

### 4. Gait Silhouette Extraction & Indexing
Extract normalized $64\times 64$ silhouettes via YOLOv8-seg and index $4,096$-d gait vectors into Qdrant:
```bash
python -m src.gait.index_gait --part 0/1 --fmt cxcyhw --K 3
```

### 5. Fine-Tuning Vision-Language Models
Train contrastive text-to-visual models using symmetric InfoNCE loss:
```bash
# Fine-tune Text-to-Person
python -m training.person.train --epochs 8

# Fine-tune Text-to-Vehicle
python -m training.vehicle.train --epochs 8
```
The vehicle model used by the app (`models/finetuned/vehicle/clip_vehicle.pt`) is trained on CityFlow for
cross-camera re-ID: an image-to-image loss across cameras plus an image-to-text loss so text search keeps working,
with scene S02 held out. Then re-embed the vehicle index:
```bash
python -m training.vehicle.train_vehicle_reid --epochs 12     # report: outputs/reports/vehicle_reid_ft.json
QDRANT_URL=http://localhost:6335 python -m src.vehicle.embed_ft --kind vehicle --collection vehicle_ft
```
`training/vehicle/finetune_clip.py` is the earlier text-only version (CityFlow-NL, report `vehicle_ft.json`).

### 6. Video Super-Resolution (BasicVSR++)
BasicVSR++ (4x) in plain PyTorch (`src/sr/basicvsrpp.py`; deformable conv from `torchvision`, no mmcv build), fine-tuned from the official REDS4 checkpoint on MEVA. Training pairs are built by blurring, 4x downscaling, adding noise and H.264-compressing MEVA frames, with whole cameras held out for validation.
```bash
# 0. official REDS4 weights
mkdir -p models/pretrained && curl -L -o models/pretrained/basicvsrpp_reds4.pth \
  https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth

# 1. training pairs from raw MEVA videos (not data/processed/chunks, which are already re-encoded)
python -m training.sr.prepare_meva /path/to/meva --out data/processed/sr_meva

# 2. fine-tune (resumes from models/finetuned/sr/last.pth if re-run; --max-hours stops cleanly before a job limit)
python -m training.sr.train --iters 30000 --max-hours 23

# 3. pretrained vs fine-tuned vs bicubic on the held-out cameras -> outputs/reports/sr_eval.json
python -m eval.sr.eval_sr

# enhance one clip
python -m src.sr.enhance in.mp4 out.mp4
```
**Using the trained model (no training needed):** the final v2 weights are committed at `models/finetuned/sr_v2/basicvsrpp_meva.pth` (29 MB) and `configs/models.yaml` already points to them, so a fresh clone works after `pip install -r requirements.txt` plus [ffmpeg](https://ffmpeg.org/download.html) on the PATH (`brew install ffmpeg` on macOS; it is a system tool, not a pip package). Run from the repo root:
```bash
python -m src.sr.enhance in.mp4 out.mp4
```
It uses an NVIDIA GPU automatically if CUDA is available, otherwise the CPU. On CPU it is slow (about 7 s per 1920 px output frame on an Apple M-series laptop, so roughly 30 min for a 10 s clip at 30 fps): use short clips, or lower `sr.in_width` in `configs/pipeline.yaml` (output is 4x the input width). `sr.tta: 8` gives the best quality (+0.15 dB) but is 8x slower. If the fine-tuned file is missing, the code falls back to the REDS4 pretrained model and prints a warning; that model is worse than bicubic on CCTV.

Set `sr.enabled: true` in `configs/pipeline.yaml` to enhance the result clips of the command-line search (`python -m src.query.search "a person in a red jacket"`, which trims clips in `src/query/trim.py`). The web app streams the original footage and does not apply super-resolution. The default data settings give ~280 train sequences of 50 frames (~14k frames) from 5 videos per camera; on one H100 30k iterations should take roughly 4–7 h.

---

## 🛠️ Tech Stack

- **Computer Vision**: PyTorch, Torchvision, Ultralytics YOLOv8, ByteTrack, OpenGait
- **Vision-Language Models**: OpenAI CLIP (ViT-B/32), Microsoft X-CLIP, Qwen2.5-VL-7B
- **Databases**: Qdrant (HNSW Cosine & Euclidean Indexing), SQLite (WAL Mode)
- **Search & Ranking**: Rank-Aware BM25, Reciprocal Rank Fusion (RRF)
- **API & Frontend**: FastAPI, Uvicorn, Vanilla HTML5/CSS3/ES6 JavaScript (No bulky node_modules)

---

## 🧪 Tests

```bash
pytest tests
```

