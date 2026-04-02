# ⚽ Multi-Object Detection & Persistent ID Tracking
### Football Match — Computer Vision Pipeline

---

## Video Source
**URL:** https://www.youtube.com/watch?v=Rfylh5wwReI  
**Segment:** 2:00 → 2:45 (45-second broadcast tactical wide view)  
**Reason chosen:** ~22 players visible, real-world challenges — occlusion, similar jerseys, camera motion.

---

## Pipeline at a Glance

```
YouTube URL
    └─► yt-dlp download (720p MP4)
         └─► FFmpeg trim (2:00–2:45)
              └─► Frame loop (stride = 1)
                   ├─► YOLOv8x detection  (class=person, conf ≥ 0.35)
                   ├─► ByteTrack          → persistent track IDs
                   ├─► Annotation         → bbox + ID + speed trail
                   └─► VideoWriter        → tracked_output_h264.mp4
                        ├─► Heatmap         → heatmap.png
                        ├─► Trajectory map  → trajectory_map.png
                        ├─► Count plot      → player_count_over_time.png
                        ├─► Speed stats     → speed_stats.csv
                        └─► Team clusters   → team_clusters.png
```

---

## Model & Tracker Choice

| Component | Choice | Why |
|---|---|---|
| Detector | YOLOv8x | Highest COCO mAP in YOLOv8 family; ~30ms/frame on T4 |
| Tracker | ByteTrack | Two-pass IoU + Kalman; no Re-ID embedding needed; best for same-jersey players |
| Annotator | supervision | Clean API for bbox, labels, trails, coloured per-track lookup |

---

## Installation

### Option A — Google Colab (recommended)
1. Open `Football_MultiObject_Tracking.ipynb` in Google Colab
2. Set Runtime → **T4 GPU**
3. Run all cells top-to-bottom

### Option B — Local
```bash
# Python 3.9+
pip install ultralytics supervision yt-dlp scipy scikit-learn
pip install opencv-python numpy matplotlib Pillow tqdm pandas
```

**FFmpeg** must be on your PATH:
```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html and add to PATH
```

---

## How to Run

```bash
# Run the notebook sequentially (Colab)
# Or execute as a script:
jupyter nbconvert --to script Football_MultiObject_Tracking.ipynb
python Football_MultiObject_Tracking.py
```

All outputs are written to `/content/` (Colab) or the working directory (local).

---

## Output Files

| File | Description |
|---|---|
| `tracked_output_h264.mp4` | Annotated video — bounding boxes, IDs, speed, trail |
| `heatmap.png` | Gaussian-smoothed player density heatmap overlaid on pitch |
| `trajectory_map.png` | Full 45s trajectory of every tracked player |
| `player_count_over_time.png` | Active track count per frame with rolling average |
| `speed_stats.csv` | Per-player avg / peak / median speed (km/h, estimated) |
| `speed_chart.png` | Top-10 fastest players bar chart |
| `team_clusters.png` | KMeans jersey-colour clustering scatter plot |
| `dashboard_summary.png` | 4-panel summary figure (screenshot + heatmap + trajectory + count) |
| `screenshots/` | Key frame snapshots for report / README |

---

## Assumptions

- Video is a broadcast football match at approximately 720p, 25–30 fps
- Full pitch width (~68 m) occupies approximately 1200 pixels horizontally (speed calibration)
- Only the `person` class is tracked (COCO class 0); ball and goalposts are excluded
- Frame stride = 1 (every frame processed); adjust `FRAME_STRIDE` for speed vs quality trade-off
- Lost track buffer = 30 frames (~1 second at 30 fps) — long enough to handle camera pans

---

## Limitations

| Limitation | Root Cause |
|---|---|
| ID switch at player crossing | IoU-only matching cannot distinguish two players crossing at same height |
| Speed estimation is indicative | Assumes fixed camera; no homography calibration |
| Team clustering is heuristic | KMeans on HSV mean — fails if jersey colours are similar |
| Boundary players may drop | Partial bounding boxes → lower confidence → missed track |
| No cross-shot re-identification | If camera cuts or zooms hard, old IDs are lost |

---

## Configuration (Cell 3)

All parameters are centralised in **Cell 3** of the notebook:

```python
CONF_THRESH    = 0.35    # raise → fewer false positives
LOST_BUFFER    = 30      # raise → IDs survive longer occlusion
MATCH_THRESH   = 0.80    # lower → more permissive track matching
TRAIL_LEN      = 40      # raise → longer trajectory trail
FRAME_STRIDE   = 1       # raise → faster but choppier output
```

---

## Optional Enhancements Implemented

- ✅ Trajectory visualisation (per-player colour-coded paths)
- ✅ Movement heatmap (Gaussian-smoothed density, blended on pitch)
- ✅ Object count over time (with rolling average)
- ✅ Speed estimation (pixel displacement → km/h)
- ✅ Team / role clustering (KMeans on jersey HSV colour)
- ✅ Summary dashboard (4-panel figure)
- ✅ HUD overlay on output video (frame, time, player count, model name)

---

## Technical Report

See the final markdown cell in `Football_MultiObject_Tracking.ipynb` for the full 2-page technical report covering model choice, tracking algorithm rationale, ID consistency strategy, observed challenges, and possible improvements.

---

## Repository Structure

```
football_tracker_submission/
├── Football_MultiObject_Tracking.ipynb   ← main notebook (all 15 cells)
├── README.md                             ← this file
├── tracked_output_h264.mp4               ← annotated output video
├── heatmap.png
├── trajectory_map.png
├── player_count_over_time.png
├── speed_stats.csv
├── speed_chart.png
├── team_clusters.png
├── dashboard_summary.png
└── screenshots/
    ├── frame_0005.jpg
    ├── frame_0050.jpg
    ├── frame_0120.jpg
    ├── frame_0200.jpg
    └── frame_0300.jpg
```

---

*Assignment: Multi-Object Detection and Persistent ID Tracking in Public Sports/Event Footage*
