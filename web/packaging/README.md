# VSL Studio + pitch deck — portable Ubuntu bundle

Snapshot: 27 November 2026. Target: Linux x86-64; Ubuntu 24.04 or newer recommended.
The package includes portable CPython 3.13, an offline wheelhouse, pose checkpoints,
both matching libraries, all 164 projected views, 400 original example videos,
reference skeletons, and the local Qwen3-1.7B sentence model. It also includes the
current HTML pitch deck, all its media and fonts, and `pitch_deck.pdf`.

## Copy, extract, run

Copy the archive and its `.sha256` file to the other laptop. Allow at least 20 GiB
free for extraction, setup and new recordings, in addition to the archive itself.
Use a normal Linux filesystem such as ext4; the Python runtime contains symlinks.

```sh
sha256sum -c VSL-Studio-linux-x86_64.tar.zst.sha256
tar --zstd -xf VSL-Studio-linux-x86_64.tar.zst
cd vsl-studio
./setup.sh
./start.sh
```

If `tar` reports that `zstd` is missing, install it with `sudo apt install zstd`.
If setup reports missing system dependencies, install them once:

```sh
sudo apt update
sudo apt install ffmpeg g++ libgl1 libglib2.0-0t64 libssl3t64
./setup.sh
```

No Python, Node, pip installation, model download, or API key is needed. Setup uses
the included Python runtime and wheelhouse. Only installing missing Ubuntu system
packages requires internet. Keep the extracted folder intact. If you move it after
setup, remove only `research/.venv` and run `./setup.sh` again.

Wait for `Ready`, then open <http://127.0.0.1:8765>. Camera access works on localhost.
Keep the terminal open; press Ctrl+C to stop. CPU is the default so no NVIDIA driver
is needed. CPU live recognition runs slower than the source laptop's GPU runtime.

## Pitch deck

```sh
./pitch.sh
```

Open <http://127.0.0.1:8766/>. Arrow keys navigate slides; press F for fullscreen.
The deck works offline, including videos and fonts. You can also open
`presentation/pitch/index.html` directly in a browser, or use `pitch_deck.pdf`.
External source links still need internet. The deck is independently available in
`VSL-Pitch-offline.zip` beside the full app archive and runs on any modern browser.

## Included behavior and data

- Current website includes upload/live matching, manual and pause capture controls,
  capture comparison, Follow a Sign, word enrollment, three-camera capture rooms,
  and reviewed-word sentence generation.
- Projected 3D library: 7,940 frozen templates across 400 words; 41 yaw bins and
  four hand-visibility patterns. Native 2D: 8,855 frozen templates.
- Pose checkpoints, the Qwen model and frozen retrieval code keep their original
  checksums. The native bundle root is changed to `.` in this deployment only;
  launchers always change to the extracted app directory.
- New jobs, saved words and camera captures stay in the extracted folder. Personal
  runs, captures, enrollment records, LAN certificates and credentials from the
  source laptop are excluded.
- `PACKAGE-MANIFEST.json` records every packaged file's SHA-256. Run
  `.runtime/python/bin/python3.13 verify_package.py` for a full integrity check.

## Options and troubleshooting

```sh
./start.sh --port 8875              # If the default port is busy
./start.sh --llm off                # Recognition without sentence generation
./start.sh --backend native         # Previous 2D matching library
```

The packaged llama.cpp build requires a compatible x86-64 CPU and glibc; Ubuntu
older than 24.04 is not validated. The default runtime is CPU-only. Optional NVIDIA
setup requires internet and a compatible driver:

```sh
PATH="$PWD/.runtime:$PATH" research/.venv/bin/python web/setup_gpu.py
web/.venv-gpu/bin/python web/server.py \
  --device cuda --checkpoints "$PWD/web/data/checkpoints"
```

The website does not serve the pitch deck; `pitch.sh` uses a separate local port.
For phones or other computers accessing the camera UI, configure same-origin HTTPS
on the destination; this package does not copy source-laptop TLS keys or settings.
The full dataset and training/reconstruction caches are not included. Frozen
deployment assets support the demo and reference previews without rebuilding banks.
