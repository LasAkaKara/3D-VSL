# VSL Studio — isolated Vietnamese Sign Language recognition demo

A local website for the research method in `../research`. It is self-contained: `signlib/` holds
the runtime copy of the retrieval method and the capture-room geometry.

- **Recognize signs**: upload a video or sign live to the camera. Each sign returns five ranked
  word candidates. Live mode supports pause-separated word proposals and manual start/stop.
- **Two matching libraries**:
  - **Reconstructed 3D signs** (default): 7,940 fused 3D templates (20-word sample in the submission), projected to the camera's
    estimated angle and matched with per-channel KISSME DTW, mirroring, hub correction and a
    hand-visibility gate.
  - **2D native**: the earlier front-camera library. Words you add from one camera are saved here.
- **Add a word**: review a labelled clip from one camera, or tick **3 cameras → 3D library** to add two
  phones as left and right views. A three-camera take is reconstructed in 3D and added to the 3D
  library. (The older `/capture-room` page, where each phone records itself, still works.)
- **Follow a Sign** shows the matched reference skeleton. **Sentence generation** turns the
  word queue into a sentence with a local Qwen3-1.7B model or another LLM provider.

## Run

Set up the Python environment in `../research` (see the top-level README quick start), then from the project root:

```sh
research/.venv/bin/python web/server.py --threads 4           # CPU
web/.venv-gpu/bin/python web/server.py --device cuda          # GPU pose (first: research/.venv/bin/python web/setup_gpu.py, needs uv)
```

Open <http://127.0.0.1:8765>. Requirements: FFmpeg/ffprobe and `g++` (the DTW kernel compiles on first start).

| Option | Effect |
|---|---|
| `--backend projected\|native` | default matching library |
| `--port 8875`, `--threads 4` | port; pose threads |
| `--llm off\|local\|env` | sentence model; off unless `web/.local-llm/` holds the Qwen3-1.7B files, or `env` for an API |
| `--runs`, `--gallery`, `--takes` | storage for jobs, added words and three-camera recordings |
| `--checkpoints`, `--projected-artifacts`, `--projected-views`, `--bundle` | model and library locations |

## Data the website uses

| Folder | Contents | Used when |
|---|---|---|
| `data/checkpoints/` | YOLOX-M, RTMW-X (2D pose), RTMW3D-X (3D enrollment); fetch with `python web/download_models.py` | always |
| `data/projected-7940/` | full 3D library, 400 words (built from research data, ~8.7 GB) | if present |
| `data/projected-sample/` | 3D library restricted to the 20 words in `data/sample-words.json` | otherwise |
| `research/data/work/retrieval_fix_v1/` | full 2D library (research outputs) | if present |
| `data/native-2d/` | 2D library for the 20 sample words | otherwise |
| `data/gallery/`, `data/takes/`, `runs/` | words you add, three-camera recordings, query jobs (created on use) | |

Follow a Sign shows VSL400 reference videos, so it lists only your own added words unless the VSL400 zips are in
`research/data/`.

### Full 400-word libraries

With the research data in place (`research/README.md`; notebook `05_main_results` writes the configuration):

```sh
OPENBLAS_NUM_THREADS=1 research/.venv/bin/python web/build_projected.py
OPENBLAS_NUM_THREADS=1 research/.venv/bin/python web/build_projected_views.py --workers 2
```

This writes `web/data/projected-7940/`; the 2D library is read from the research outputs directly. To rebuild a
skeleton-only sample for another word list from the full libraries:

```sh
research/.venv/bin/python web/packaging/build_sample.py --output web/data --words my_words.json
```

## Phones over HTTPS (capture rooms)

From `web/`, start `./start-gpu.sh`, then `./start-https.sh` in a second terminal. The launcher finds
this laptop's address on the 172.20.10.x hotspot and prints the phone address and a CA certificate
link. Install that certificate on each phone once. Keep `.runtime/https/data` private: it holds this
laptop's certificate authority. Camera pages use HTTPS on port 8443; port 8081 only serves the CA
certificate. HTTPS adds no authentication, so use the demo on a trusted network.

## Other cameras (USB webcam, Android phone)

The **camera picker** next to Camera / Upload / Record lists every camera the browser sees, so a USB webcam or an
Android phone in USB-webcam mode works with no setup in the site:

- **Android over USB-C:** Android 14 QPR1+ offers *Webcam* under the USB notification (USB preferences). Otherwise,
  `scrcpy --video-source=camera --camera-size=1280x720 --v4l2-sink=/dev/videoN --no-playback` after
  `sudo modprobe v4l2loopback`. Then pick that camera.
- **Android over Wi-Fi:** choose *Android phone (Wi-Fi)*. Start the HTTPS proxy (`./start-https.sh`), open
  `https://<laptop-address>:8443/phone-camera` in Chrome on the phone and type the 6-digit code shown on the Studio
  page. Video goes straight from the phone to the browser over WebRTC on the local network (720p, up to 30 fps,
  ~6 Mbit/s cap, no mobile data); the server only relays the connection setup (`phone_camera.py`). The panel shows
  received resolution, fps and buffering; capture refuses to start below 15 fps or a 480 px short side.
- **Three cameras in Add a word:** tick *3 cameras → 3D library*. Two codes appear, one per side phone; each phone pairs
  exactly as above and its live view shows on the page. Recording records this computer's camera and both phone
  streams in this browser at once; *Process 3-camera take* uploads them to a local capture room
  (`POST /api/capture-rooms?local=1`, then `upload?view=front|left|right`), runs the same 3D reconstruction as the
  capture room and shows the 3D preview and trimmed videos for review before publishing. Hold still for the first
  and last second; both are trimmed.


| Route | Purpose |
|---|---|
| `GET /api/health` | readiness, libraries, model identity |
| `POST /api/queries?backend=projected` | raw video body → job id (`GET /api/queries/{id}` for status, Top-5, preview, pose) |
| `POST /api/enrollments?label=…`, `POST /api/enrollments/{id}/publish` | add a word to the 2D library |
| `GET/DELETE /api/templates[/{id}]` | added words |
| `/api/live`, `/api/capture-rooms`, `/api/follow-signs`, `/api/translate` | live camera, phone capture rooms, reference skeletons, sentences |

Jobs are stored under `web/runs/{id}/` (upload, native pose, preview, result) and pruned after 24 hours.
Uploads and pose files are not served as static files.

## Processing contract

Uploads must be 0.5–12 s, at most 50 MiB and 720 frames, between 64 px and 4K. Every native frame is
decoded with its timestamp; YOLOX-M + RTMW-X (384×288) give 133 keypoints; frames with several people
are rejected, and missing detections stay missing. A match whose best distance exceeds the
library's cutoff (5 for 3D or weighted 2D, 80 for learned 2D) is shown as **No sign found**.

## Tests and packaging

```sh
research/.venv/bin/python -m unittest discover -s web -p 'test_*.py'
```

`packaging/build_sample.py` builds the 20-word sample libraries; `packaging/build.py` builds the full offline
Ubuntu bundle (website, pitch deck, models, libraries; see `packaging/README.md`).
