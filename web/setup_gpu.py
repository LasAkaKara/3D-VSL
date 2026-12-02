"""Install a GPU overlay without modifying the existing pipeline environment."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("Install uv before running GPU setup.")
    base = ROOT / "research/.venv/bin/python"
    overlay = ROOT / "web/.venv-gpu"
    env = dict(os.environ)
    env.setdefault("UV_CACHE_DIR", str(Path(tempfile.gettempdir()) / "vsl-gpu-uv-cache"))
    if not (overlay / "bin/python").exists():
        subprocess.run([uv, "venv", "--python", str(base), str(overlay)], env=env, check=True)
    dependency_dir = subprocess.check_output([str(base), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip()
    overlay_dir = subprocess.check_output([str(overlay / "bin/python"), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip()
    (Path(overlay_dir) / "pipeline_dependencies.pth").write_text(dependency_dir + "\n")
    subprocess.run([uv, "pip", "install", "--python", str(overlay / "bin/python"),
                    "-r", str(ROOT / "web/requirements-gpu.txt")], env=env, check=True)
    print("GPU overlay ready. Start web/.venv-gpu/bin/python web/server.py --device cuda")


if __name__ == "__main__":
    main()
