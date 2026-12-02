"""Stage 1 comparison grid in the pitch-deck style (columns = evidence source,
rows = frames). Run from the repository root:
    python3 report/figures/make_stage1_figures.py
Reads presentation/pitch/media/fail_*.jpg (take 010495, "Thanh pho").
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

MEDIA = Path("presentation/pitch/media")
OUT = Path(__file__).parent
INK, MUTED, RED = "#2b2b2b", "#7a7a76", "#d64535"
ASPECT = 400 / 290  # common crop so every panel has the same shape

COLUMNS = [  # (file stem, header)
    ("front", "Front camera alone"),
    ("left", "Left camera"),
    ("right", "Right camera"),
    ("raw", "Three cameras vote"),
    ("rts", "+ EKF + RTS"),
]
FRAMES = [58, 59]


def crop(img):
    w, h = img.size
    if w / h > ASPECT:
        nw = int(h * ASPECT)
        return img.crop(((w - nw) // 2, 0, (w + nw) // 2, h))
    nh = int(w / ASPECT)
    return img.crop((0, (h - nh) // 2, w, (h + nh) // 2))


def rounded(ax, im):
    shown = ax.imshow(im)
    h, w = im.shape[:2] if hasattr(im, "shape") else (im.size[1], im.size[0])
    box = FancyBboxPatch((-0.5, -0.5), w, h, boxstyle="round,pad=0,rounding_size=14",
                         transform=ax.transData, facecolor="none", edgecolor="none")
    ax.add_patch(box)
    shown.set_clip_path(box)
    ax.set_axis_off()


def comparison_grid():
    fig = plt.figure(figsize=(7.2, 2.5))
    grid = fig.add_gridspec(len(FRAMES), len(COLUMNS), left=0.105, right=0.995,
                            top=0.86, bottom=0.06, wspace=0.05, hspace=0.06)
    for r, frame in enumerate(FRAMES):
        for c, (stem, header) in enumerate(COLUMNS):
            ax = fig.add_subplot(grid[r, c])
            rounded(ax, crop(Image.open(MEDIA / f"fail_{stem}_{frame}.jpg").convert("RGB")))
            if r == 0:
                ax.set_title(header, fontsize=8, color=INK, fontweight="bold", pad=4)
            if c == 0:
                ax.text(-0.08, 0.5, f"FRAME {frame}", transform=ax.transAxes, rotation=0,
                        ha="right", va="center", fontsize=7, color=MUTED, fontweight="bold")
    fig.savefig(OUT / "stage1_onecam.pdf", dpi=300)


if __name__ == "__main__":
    comparison_grid()
