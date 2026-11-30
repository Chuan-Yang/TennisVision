# TennisVision — Architecture Plan (draft v0.2, 2026-11-29)

Tennis-only, single-camera video analysis **web app**. Upload a recorded session → get shot speeds, bounce map, rally stats, trimmed video, and a written debrief.

## Decisions

| Topic | Decision |
|---|---|
| Product | Web app |
| Format | Singles only |
| Mode | **Practice / rally mode first.** Match mode (serves, scoring) deferred to post-v1 |
| Speed ground truth | No radar → validate via slow-mo side camera + SwingVision comparison (see Evaluation) |
| Processing | Offline, after upload (not live) |
| Repo | Private GitHub repo under personal account |

## Goals

| # | Feature | v1? | Output |
|---|---|---|---|
| 1 | Ball speed | ✅ | km/h per shot |
| 2 | Bounce location | ✅ | court coords (m), in/out/net, minimap |
| 3 | Analysis | ✅ | session stats + plain-language debrief |
| 4 | Point count | ⏸ deferred | scoreboard (match mode) |
| 5 | Highlights / dead-time cut | ✅ | trimmed video, top-rally reel |
| 6 | Rally length | ✅ | hits per rally |

Non-goals (v1): live/real-time, doubles, spin measurement, line-call challenges, native mobile app.

## Recording assumptions

- Single static phone camera behind one baseline, elevated, whole court visible (as in reference clip `~/Downloads/Original.mp4`).
- 30 fps minimum, **60 fps recommended**, 1080p+.
- App ships a short recording guide (mount height, centering, fps).

## System overview

```mermaid
flowchart LR
  subgraph Browser
    UI[Web UI<br/>Next.js]
  end
  subgraph Backend
    API[API<br/>FastAPI]
    DB[(Postgres)]
    Q[(Job queue<br/>Redis)]
  end
  subgraph Processing
    W[GPU worker<br/>CV pipeline]
  end
  OS[(Object storage<br/>videos, artifacts)]

  UI -- presigned upload --> OS
  UI -- REST --> API
  API --> DB
  API -- enqueue job --> Q
  Q --> W
  W -- read video / write outputs --> OS
  W -- results + progress --> DB
  UI -- stream video --> OS
```

### Flow
1. User creates a session → API returns presigned URL → browser uploads video **directly to object storage** (multipart, resumable; files are 100 MB – several GB).
2. API enqueues `analyze_session` job.
3. GPU worker runs the CV pipeline, writes per-stage progress to DB.
4. Results stored as structured rows (shots, bounces, rallies) + artifacts (trimmed video, highlight reel).
5. UI shows the session viewer.

### Session viewer (key UX)
- Video player with **overlays drawn client-side** (canvas over `<video>`) from shot JSON: minimap, shot card, rally counter. No re-encode needed to view; toggleable.
- Interactive minimap: click a dot → seek to that shot. Filter by stroke, player, in/out.
- Shot list + stats charts; debrief text with timestamp links.
- **Correction tools**: fix stroke type, delete false shot, move bounce. Edits feed stats and become training labels.
- Export: server-side burned-in overlay video (for sharing).

## CV pipeline (worker)

Packaged as a standalone Python library + CLI (`tv analyze video.mp4`) so it runs locally without the web stack.

```mermaid
flowchart LR
  D[Decode] --> C[Court calibration]
  D --> B[Ball detection]
  D --> P[Players + pose]
  B --> T[Ball track]
  T --> E[Events: hit / bounce / net]
  P --> E
  C --> E
  E --> S[Shot builder]
  S --> R[Rally segmentation]
  R --> H[Highlights]
  S --> A[Analytics + debrief]
```

1. **Decode** — PyAV/ffmpeg, exact per-frame timestamps (phones record variable frame rate).
2. **Court calibration** — detect 14 court keypoints → homography image ↔ court plane (meters). Fallback: user clicks 4 corners in the UI. Re-check periodically for camera drift. Foundation for speed, landing, in/out.
3. **Ball detection** — TrackNet-style heatmap model over 3 consecutive frames (generic detectors miss tiny blurred balls). Fine-tune on own footage.
4. **Ball tracking** — outlier removal, gap interpolation, split into flight segments.
5. **Players + pose** — person detector + ByteTrack; keep only people whose feet map onto our court (drops adjacent courts); near/far identity; pose keypoints.
6. **Events** — hit (velocity reversal near player), bounce (vertical velocity change, no player near), net. Rules first → small classifier once labels exist. Bounce pixel → homography → exact court position.
7. **Shot builder**
   - Landing: first bounce after hit → court xy, in/out, depth zone.
   - Speed: hit position (player feet + contact height from pose) + bounce position (exact) + fit projectile-with-drag model to the 2D track → initial 3D velocity → **post-contact speed** (radar convention, same as SwingVision).
   - Stroke: forehand / backhand / volley / feed from pose sequence + ball side.
8. **Rally segmentation (practice mode)** — rally ends on ball lost > N s, out, net, or double bounce. Rally length = hit count.
9. **Highlights** — keep each rally ± padding, drop dead time; reel = top N rallies by length / max speed.
10. **Analytics + debrief** — per-player aggregates; stats JSON → Claude → plain-language strengths/weaknesses with timestamp links.

### Deferred: match mode
Serve detection (pose + toss), fault logic, point winner, deterministic scoring engine (games/sets/deuce/tiebreak) with manual correction. Pipeline design leaves room: rally segmentation becomes point segmentation.

## Data model (Postgres)

```
user        id, email, created_at
session     id, user_id, title, recorded_at, video_key, fps, status, progress, homography, mode
player      id, session_id, side_at_start (near|far), label
rally       id, session_id, start_t, end_t, length, end_reason
shot        id, rally_id, player_id, t_hit, stroke, speed_kmh, avg_speed_kmh, bounce_id, result (in|out|net), edited
bounce      id, session_id, t, img_x, img_y, court_x_m, court_y_m, in_bounds
artifact    id, session_id, kind (trimmed|highlights|overlay_export|debrief), key
job         id, session_id, stage, status, error, started_at, finished_at
```

## Stack

| Layer | Choice | Why |
|---|---|---|
| Frontend | Next.js + TypeScript, Tailwind, canvas overlays | standard, fast to build |
| API | FastAPI (Python) | same language as pipeline; shared models |
| DB | Postgres | relational stats queries |
| Queue | Redis + arq/RQ | simple job queue |
| Object storage | S3-compatible (Cloudflare R2 / S3); MinIO locally | large videos, presigned uploads |
| ML | PyTorch | MPS on Mac for dev, CUDA in cloud |
| Video | PyAV + ffmpeg, OpenCV | |
| GPU compute (prod) | Serverless GPU (Modal / RunPod style) | pay per job, no idle GPU cost |
| Auth | Managed (e.g. Clerk, Supabase Auth) | don't build auth |
| Local dev | docker-compose: Postgres, Redis, MinIO; worker on host for MPS | |

**License check needed**: Ultralytics YOLO is AGPL-3.0 — serving it in a web app counts as network use; fine while private/personal, blocker if commercialized. Check TrackNet / court-keypoint repo licenses before adopting weights.

## Repo layout (monorepo)

```
TennisVision/
  apps/web/            Next.js frontend
  services/api/        FastAPI app
  services/worker/     queue consumer, calls pipeline
  pipeline/            Python package: CV pipeline + CLI
  models/              model configs (weights NOT in git)
  tools/labeling/      labeling utility
  docs/
  docker-compose.yml
  data/                gitignored: videos, labels, outputs
```

## Evaluation

Ground truth = hand-labeled clips (hits, bounces, rally boundaries).

**Speed without a radar:**
1. **Slow-mo side camera** — second phone at 240 fps, perpendicular to ball path, two marked points a known distance apart in frame. Distance ÷ frame-count time = ground-truth speed. Do ~30 shots per session. Primary method.
2. **SwingVision comparison** — run same clip through both; consistent baseline (not ground truth; SwingVision has no radar either).
3. **Physics sanity** — speed decay along flight must match drag model; out-of-range values flagged.

| Component | Metric | v1 target |
|---|---|---|
| Ball detection | recall / precision within 5 px | > 85% / > 90% |
| Bounce location | court error | < 30 cm near half, < 60 cm far half |
| Speed | error vs slow-mo ground truth | ±10% |
| Hit detection | F1 | > 90% |
| Rally segmentation | boundary F1 | > 90% |

## Milestones

| M | Scope | Delivers |
|---|---|---|
| M0 | Repo, pipeline skeleton + CLI, decode, labeling tool, label reference clip | test harness |
| M1 | Court calibration + ball detection + bounce detection | **#2** bounce map (CLI output) |
| M2 | Players + hits + shot builder + slow-mo validation | **#1** speed, stroke |
| M3 | Rally segmentation + highlights | **#6** rally length, **#5** dead-time cut |
| M4 | Web app v1: upload, job queue, session viewer with client-side overlays, corrections | usable web app (local) |
| M5 | Analytics + LLM debrief | **#3** |
| M6 | Deploy: cloud storage, serverless GPU, auth | hosted private app |
| Later | Match mode: serve detection + scoring | **#4** |

Pipeline first (M0–M3) via CLI — validates the hard CV parts before investing in web UI.

## Risks

- **Far-side ball/player tiny** (≈20 px player in reference clip) → larger far-half errors. Mitigate: higher mount, 60 fps, 1080p+.
- **30 fps phone video** → blur + coarse timing → speed error.
- **Adjacent courts / net occlusion** → false detections; court mask via homography.
- **Large uploads** → multipart resumable upload to storage, never through the API.
- **GPU cost** → estimate per minute of video after M3 benchmarks.
- **Training data** → labeling time; UI corrections become labels over time.
