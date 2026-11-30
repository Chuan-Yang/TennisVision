# TennisVision — Architecture Plan (draft v0.3, 2026-11-29)

Tennis-only, single-camera video analysis **web app**. Upload a recorded session → get shot speeds, bounce map, rally stats, trimmed video, and a written debrief.

## Decisions

| Topic | Decision |
|---|---|
| Product | Web app |
| Format | Singles only |
| Mode | **Practice / rally mode first.** Match mode (serves, scoring) deferred to post-v1 |
| Speed ground truth | No radar → validate via slow-mo side camera + SwingVision comparison (see Evaluation) |
| Processing | Offline, after upload (not live) |
| Video storage | Videos kept in Cloudflare R2 (decided 2026-11-30, replacing "temporary copy only"). The browser uploads straight to R2, and playback comes from R2. |
| Access | Invite-only (Supabase Auth, email code; sign-ups off). One shared library for everyone invited. See [DEPLOY.md](DEPLOY.md) |
| Compute | Self-hosted worker on own Mac. It pulls queued jobs from Supabase, so no inbound connection is needed. Serverless GPU optional later |
| Cost target | $0 during development, ~$0–10/month hosted for personal use |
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
  subgraph User-owned
    LF[Local video file]
    GD[(Google Drive)]
  end
  subgraph Browser
    UI[Web UI<br/>Next.js]
  end
  subgraph Backend
    API[API<br/>FastAPI]
    DB[(Postgres<br/>results only)]
    Q[(Job queue<br/>Redis)]
  end
  subgraph Processing
    W[Worker<br/>CV pipeline<br/>own Mac or serverless GPU]
  end
  TMP[(Temp storage<br/>R2, auto-delete ≤ 24 h)]

  LF -- presigned upload --> TMP
  GD -- worker fetches via Drive API --> W
  UI -- REST --> API
  API --> DB
  API -- enqueue job --> Q
  Q --> W
  TMP --> W
  W -- results + progress --> DB
  W -- exports: trimmed / highlights --> GD
  W -- exports: download link --> TMP
  LF -. plays locally .-> UI
  GD -. streams .-> UI
```

### Storage model: user owns the video
Videos are large (100 MB – several GB). We never keep them long-term.

| Data | Where | Retention |
|---|---|---|
| Original video | User's device or Google Drive | user's choice |
| Processing copy | Temp object storage (R2) | deleted after job, max 24 h (bucket lifecycle rule) |
| Results (shots, bounces, rallies, stats) | Postgres | kept; KB per session |
| Exports (trimmed, highlights, overlay) | Saved to user's Drive, or temp download link | temp copy deleted ≤ 24 h |

**Video sources (`session.video_source`):**
- `local` — user picks file in browser → multipart resumable upload to temp storage. For viewing, user re-opens same local file; app checks it matches by size + duration + content hash of first/last chunks (stored at upload).
- `gdrive` — user signs in with Google, picks file via Google Picker. OAuth scope **`drive.file`** only (access limited to files user picks or app creates → non-sensitive scope, no paid security assessment). Worker downloads via Drive API directly; browser streams from Drive for viewing. Exports written back to a `TennisVision/` folder in user's Drive.
- Later: Dropbox, OneDrive (same pattern). **iCloud not possible** (no public web API) → iPhone users upload from Files/Photos as `local`.

**Trade-off:** if user deletes/moves original, session loses video playback (stats remain). Re-analysis needs the file again. UI shows "video unavailable — relink file".

### Flow
1. User creates session, chooses source (local upload or Drive pick).
2. API enqueues `analyze_session` job.
3. Worker fetches video (temp storage or Drive), runs CV pipeline, writes per-stage progress to DB.
4. Results stored as structured rows. Temp video deleted on success (lifecycle rule as backstop).
5. UI shows session viewer, playing user's own video with overlays.

### Session viewer (key UX)
- Video player with **overlays drawn client-side** (canvas over `<video>`) from shot JSON: minimap, shot card, rally counter. No re-encode, no server-hosted video needed to view; toggleable.
- Interactive minimap: click a dot → seek to that shot. Filter by stroke, player, in/out.
- Shot list + stats charts; debrief text with timestamp links.
- **Correction tools**: fix stroke type, delete false shot, move bounce. Edits feed stats and become training labels.
- Export: server-side burned-in overlay video (for sharing) → user's Drive or temp download link.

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
session     id, user_id, title, recorded_at, video_source (local|gdrive), video_ref (temp key or Drive file id),
            video_fingerprint (size, duration, chunk hashes), fps, status, progress, homography, mode
player      id, session_id, side_at_start (near|far), label
rally       id, session_id, start_t, end_t, length, end_reason
shot        id, rally_id, player_id, t_hit, stroke, speed_kmh, avg_speed_kmh, bounce_id, result (in|out|net), edited
bounce      id, session_id, t, img_x, img_y, court_x_m, court_y_m, in_bounds
artifact    id, session_id, kind (trimmed|highlights|overlay_export|debrief), location (gdrive|temp), ref, expires_at
job         id, session_id, stage, status, error, started_at, finished_at
```

## Stack

| Layer | Choice | Why |
|---|---|---|
| Frontend | Next.js + TypeScript, Tailwind, canvas overlays | standard, fast to build |
| API | FastAPI (Python) | same language as pipeline; shared models |
| DB | Postgres | relational stats queries |
| Queue | Redis + arq/RQ | simple job queue |
| Temp storage | Cloudflare R2 (S3-compatible, no egress fees); MinIO locally | processing copies only, lifecycle auto-delete |
| User storage | Google Drive API + Picker, `drive.file` scope | user owns videos |
| ML | PyTorch | MPS on Mac, CUDA in cloud |
| Video | PyAV + ffmpeg, OpenCV | |
| Compute | **Self-hosted worker on own Mac** (pulls jobs from hosted queue); serverless GPU (Modal / RunPod style) optional later | $0 for personal use; pay-per-second only if needed |
| Auth | Managed (e.g. Clerk, Supabase Auth) | don't build auth |
| Local dev | docker-compose: Postgres, Redis, MinIO; worker on host for MPS | |

Worker is the same code in both compute modes: it only needs queue + DB + storage credentials, and pulls jobs (no inbound connection to the Mac required).

## Cost

| Item | Dev (M0–M5) | Hosted personal use (M6+) |
|---|---|---|
| All libraries / frameworks | $0 (open source) | $0 |
| Compute | $0 (own Mac) | $0 with self-hosted worker; serverless GPU pay-per-second if added (benchmark after M3) |
| Temp storage | $0 (MinIO) | R2 free tier (~10 GB, verify current); near zero since videos auto-delete |
| Postgres / Redis | $0 (Docker) | free tiers (Supabase/Neon, Upstash) |
| Frontend hosting | — | Vercel Hobby free (non-commercial only) |
| API hosting | — | ~$0–5/month (small container) |
| Auth | — | free tier |
| Google Drive API | — | free (`drive.file`, no security assessment) |
| LLM debrief (Claude API) | cents per session | cents per session |
| Domain | — | optional, ~$10–15/year |
| GitHub private repo | $0 | $0 |

Free-tier limits change; re-verify at M6. Commercializing changes the picture: Vercel Hobby disallows commercial use, YOLO AGPL needs a paid license or replacement.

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
| M4 | Web app v1: local-file upload to temp storage, job queue, session viewer playing local file with client-side overlays, corrections | usable web app (local) |
| M5 | Analytics + LLM debrief; Google Drive source + exports | **#3**, BYO storage |
| M6 | Deploy: hosted API/DB/queue, R2 temp storage + lifecycle, auth, self-hosted Mac worker | hosted private app |
| Later | Match mode: serve detection + scoring | **#4** |

Pipeline first (M0–M3) via CLI — validates the hard CV parts before investing in web UI.

## Risks

- **Far-side ball/player tiny** (≈20 px player in reference clip) → larger far-half errors. Mitigate: higher mount, 60 fps, 1080p+.
- **30 fps phone video** → blur + coarse timing → speed error.
- **Adjacent courts / net occlusion** → false detections; court mask via homography.
- **Large uploads** → multipart resumable upload to temp storage, never through the API.
- **User deletes/moves original video** → playback lost, stats kept; "relink file" flow with fingerprint check.
- **Drive streaming quirks** (large-file playback, quotas) → fall back to "open local copy" for viewing.
- **Self-hosted worker offline** (Mac asleep) → jobs wait in queue; UI shows "queued"; serverless GPU as optional fallback.
- **GPU cost** (if serverless) → estimate per minute of video after M3 benchmarks.
- **Training data** → labeling time; UI corrections become labels over time.
