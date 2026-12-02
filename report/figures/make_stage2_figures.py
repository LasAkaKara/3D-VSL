"""Stage 2 explanatory figures from real data (system python3, numpy + matplotlib).

Query: take 001090 (signer 002), template: take 000229 (signer 001), gloss "Choi co".
  (fig_projection is unused: the report keeps the pitch-deck projection triplet)
  stage2_dtw.pdf         how one DTW distance is computed (signals, cost matrix, alignment)
  stage2_paths.pdf       the three channel alignment paths and the single joint path

Run from the repository root:  python3 report/figures/make_stage2_figures.py
Features follow Section 6.2 (shoulder-normalised 2D, 32/40/4-D channels) but use
plain Euclidean frame costs, so these are illustrations, not the learned metric.
"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
NATIVE = ROOT / "research/data/work/reconstruction_2x4l4_v1/inputs/native"
BANK = ROOT / "research/data/work/frozen_bank_v2/takes"
VIDEOS = ROOT / "research/data/VSL400/Part_1(1)/split_1"
QUERY, QUERY_VIEW, TEMPLATE = "001090", "left", "000229"

INK, MUTED, GRID = "#2b2b2b", "#7a7a76", "#e4e3df"
TRAJ, SHAPE, VEL, FLAT = "#2F62D0", "#E07A2E", "#159C86", "#2b2b2b"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})

NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP = 0, 5, 6, 7, 8, 9, 10, 11, 12
LH, RH = 91, 112
TIPS, BASES = [4, 8, 12, 16, 20], [1, 5, 9, 13, 17]
BODY_EDGES = [(LSH, RSH), (LSH, LEL), (LEL, LWR), (RSH, REL), (REL, RWR), (LSH, LHIP),
              (RSH, RHIP), (LHIP, RHIP)]
HAND_LOCAL = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
              (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18),
              (18, 19), (19, 20)]


# ---------------------------------------------------------------- loading
def native(take, view):
    z = np.load(NATIVE / view / f"{take}.npz")
    kp, sc = z["kp"].astype(float), z["score"]
    kp[sc < 3] = np.nan                       # confidence mask
    return kp, z["source_frame_indices"]


def fused(take):
    z = np.load(BANK / take / "fusion_trajectories.npz")
    return z["front__current_rts"].astype(float)


# ---------------------------------------------------------------- 2D descriptor
def normalise2d(P):
    """Shoulder-midpoint origin, clip-fixed shoulder basis, median shoulder width; y up."""
    mid = (P[:, LSH] + P[:, RSH]) / 2
    axis = np.nanmedian(P[:, RSH] - P[:, LSH], 0)
    s = np.linalg.norm(axis)
    ex = axis / s
    ey = np.array([-ex[1], ex[0]])
    if ey[1] < 0:                              # make the second axis point down the body
        ey = -ey
    Q = (P - mid[:, None]) / s
    out = np.stack([Q @ ex, Q @ ey], -1)
    out[..., 1] *= -1                          # image y points down
    return out


Q_START = T_START = 0


def resample_trim(P, step=1, which=None):
    P = P[::step]                              # step 2 = the 12.5 Hz used in matching
    w = P[:, [LWR, RWR]]
    rest = np.nanmedian(np.concatenate([w[:2], w[-2:]]), 0)
    active = np.where((np.linalg.norm(w - rest, axis=-1) > 0.25).any(1))[0]
    if len(active) >= 2:
        a, b = max(active[0] - 1, 0), min(active[-1] + 2, len(P))
        if b - a >= 4:
            P = P[a:b]
            if which:
                globals()[which] = a * step
    return P


def fill(F):
    """Linear fill of missing values along time, per coordinate (as in Sec. 6.2.3)."""
    F = F.copy()
    t = np.arange(len(F))
    for c in range(F.shape[1]):
        ok = np.isfinite(F[:, c])
        F[:, c] = np.interp(t, t[ok], F[ok, c]) if ok.any() else 0.0
    return F


def channels(P):
    traj = P[:, [LSH, RSH, LEL, REL, LWR, RWR] + [LH + i for i in TIPS] + [RH + i for i in TIPS]]
    shape = []
    for h in (LH, RH):
        root = P[:, h]
        ell = np.nanmedian(np.linalg.norm(P[:, h + 9] - root, axis=-1))
        shape.append((P[:, [h + i for i in BASES + TIPS]] - root[:, None]) / ell)
    vel = np.diff(P[:, [LWR, RWR]], axis=0, prepend=np.nan * P[:1, [LWR, RWR]]) * 25
    f = lambda a: fill(a.reshape(len(P), -1))
    return {"traj": f(traj), "shape": f(np.concatenate(shape, 1)), "vel": f(vel)}


# ---------------------------------------------------------------- DTW
def band_radius(n, m):
    return max(2, int(0.15 * max(n, m)), int(np.ceil(m / n)))


def dtw(C):
    n, m = C.shape
    r = band_radius(n, m)
    A = np.full((n + 1, m + 1), np.inf)
    A[0, 0] = 0
    for i in range(1, n + 1):
        centre = i * m / n
        for j in range(max(1, int(centre - r)), min(m, int(centre + r)) + 1):
            A[i, j] = C[i - 1, j - 1] + min(A[i - 1, j], A[i, j - 1], A[i - 1, j - 1])
    i, j, path = n, m, [(n - 1, m - 1)]
    while (i, j) != (1, 1):
        i, j = min([(i - 1, j), (i, j - 1), (i - 1, j - 1)], key=lambda p: A[p])
        path.append((i - 1, j - 1))
    return A[n, m] / (n + m), np.array(path[::-1]), r


def cost(a, b):
    return ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)


# ---------------------------------------------------------------- 3D -> 2D
def body_frame(X):
    mid = np.nanmedian((X[:, LSH] + X[:, RSH]) / 2, 0)
    ex = np.nanmedian(X[:, LSH] - X[:, RSH], 0)          # as external_projected_v1/run.py
    s = np.linalg.norm(ex)
    ex /= s
    down = np.array([0, 1.0, 0]) - ex[1] * ex            # front-camera vertical
    ey = down / np.linalg.norm(down)
    ez = np.cross(ex, ey)
    B = (X - mid) @ np.stack([ex, ey, ez], 1) / s
    return B, mid[2] / s                                  # body coords, camera distance d


def project(B, theta_deg, d):
    t = np.radians(theta_deg)
    R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    c = B @ R.T
    return d / (c[..., 2:3] + d) * c[..., :2]


def estimate_yaw(B, d, query_px):
    """Eq. (9): similarity-align the projected torso to the query's median pixel anchors."""
    anchors = [NOSE, LSH, RSH, LHIP, RHIP]
    q = np.nanmedian(query_px[:, anchors], 0)
    bq = q[:, 0] + 1j * q[:, 1]
    bq -= bq.mean()
    tmpl3 = np.nanmedian(B[:, anchors], 0)
    best = (np.inf, 0)
    for th in range(-60, 61):
        p = project(tmpl3, th, d)
        a = p[:, 0] + 1j * p[:, 1]
        a -= a.mean()
        scale = (a.conj() * bq).sum() / (np.abs(a) ** 2).sum()
        res = (np.abs(bq - scale * a) ** 2).sum() / (np.abs(bq) ** 2).sum()
        best = min(best, (res, th))
    return best[1]


def _pad(pts, idx):
    P = np.full((1, 133, 2), np.nan)
    P[0, idx] = pts
    return P


# ---------------------------------------------------------------- drawing helpers
def draw2d(ax, P, colour_body, colour_hand, lw=1.6, alpha=1.0, ls="-", head=True):
    for a, b in BODY_EDGES:
        if np.isfinite(P[[a, b]]).all():
            ax.plot(*P[[a, b]].T, color=colour_body, lw=lw, alpha=alpha, ls=ls, solid_capstyle="round")
    for h in (LH, RH):
        for a, b in HAND_LOCAL:
            if np.isfinite(P[[h + a, h + b]]).all():
                ax.plot(*P[[h + a, h + b]].T, color=colour_hand, lw=lw * 0.6, alpha=alpha, ls=ls)
    if head and np.isfinite(P[NOSE]).all():
        ax.add_patch(plt.Circle(P[NOSE], 0.18, fill=False, color=colour_body, lw=lw, alpha=alpha, ls=ls))


def clean(ax):
    ax.set_aspect("equal")
    ax.axis("off")


def video_frame(take, view, index):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "f.png"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(VIDEOS / f"{view}_view/{take}.mp4"),
                        "-vf", f"select=eq(n\\,{index})", "-vframes", "1", str(out)], check=True)
        return plt.imread(out)


# ---------------------------------------------------------------- figures
def prepare():
    qraw, qsrc = native(QUERY, QUERY_VIEW)
    traw, _ = native(TEMPLATE, "front")
    q = resample_trim(normalise2d(qraw), which="Q_START")
    t = resample_trim(normalise2d(traw), which="T_START")
    return qraw, qsrc, q, t


def fig_projection(qraw, qsrc, q, qi, ti):
    X = fused(TEMPLATE)
    B, d = body_frame(X)
    qn = normalise2d(qraw)
    theta = estimate_yaw(B, d, qraw)
    frame_q, frame_t = int(qi + Q_START), min(int(ti + T_START), len(B) - 1)

    fig = plt.figure(figsize=(7.0, 2.7))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.9, 1.25, 1, 1], wspace=0.02,
                          left=0.0, right=0.995, top=0.88, bottom=0.08)
    titles = ["(a) Query, left camera", "(b) 3D template, seen from above",
              "(c) Shown frontally", f"(d) Rotated to $\\hat\\theta={theta}^\\circ$"]

    ax = fig.add_subplot(gs[0])
    img = video_frame(QUERY, QUERY_VIEW, int(qsrc[frame_q]))
    ax.imshow(img)
    P = qraw[frame_q]
    ok = np.isfinite(P[[LSH, RSH, LHIP, RHIP]]).all(1)
    ys = P[[NOSE, LHIP, RHIP]][:, 1]
    xs = P[[LSH, RSH]][:, 0]
    cx, cy = np.nanmean(P[[LSH, RSH, LHIP, RHIP]], 0)
    h = (np.nanmax(ys) - np.nanmin(ys)) * 0.85
    ax.set_xlim(cx - h * 0.8, cx + h * 0.8)
    ax.set_ylim(cy + h * 0.75, cy - h * 0.95)
    draw2d(ax, np.where(np.isfinite(P), P, np.nan), TRAJ, SHAPE, lw=1.4)
    ax.axis("off")

    # (b) top view of the 3D template with the two cameras around it
    ax = fig.add_subplot(gs[1])
    S = B[frame_t]
    top = lambda idx: S[idx][:, [0, 2]] * [1, -1]          # x right; hands reach towards the cameras
    for a_, b_ in BODY_EDGES:
        ax.plot(*top([a_, b_]).T, color=TRAJ, lw=1.6)
    for hh in (LH, RH):
        for a_, b_ in HAND_LOCAL:
            ax.plot(*top([hh + a_, hh + b_]).T, color=SHAPE, lw=0.8)
    for th, lab, col in ((0, "front camera", MUTED), (theta, f"query camera ({theta}$^\\circ$)", INK)):
        t_ = np.radians(th)
        pos = np.array([np.sin(-t_), np.cos(t_)]) * 1.7
        ax.annotate("", xy=pos * 0.45, xytext=pos, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2))
        ax.plot(*pos, marker="s", ms=7, color=col)
        ax.text(pos[0] + (-0.15 if th == 0 else 0.15), pos[1] + 0.25, lab,
                ha="right" if th == 0 else "left", fontsize=7, color=col)
    ax.set_xlim(-1.9, 1.9); ax.set_ylim(-0.7, 2.3)
    clean(ax)

    qf = q[qi]
    for k, th in ((2, 0), (3, theta)):
        ax = fig.add_subplot(gs[k])
        tp = normalise2d(project(B, th, d))[frame_t]
        draw2d(ax, qf, "#9AA3B5", "#C9CED8", lw=2.6, head=False)   # query, grey, underneath
        draw2d(ax, tp, TRAJ, SHAPE, lw=1.5, head=False)
        A = [NOSE, LSH, RSH, LHIP, RHIP]
        err = np.nanmean(np.linalg.norm(np.nanmedian(normalise2d(project(B, th, d))[:, A], 0)
                                        - np.nanmedian(qn[:, A], 0), axis=1))
        ax.text(0, -2.35, f"torso mismatch {err:.2f}", ha="center", fontsize=7, color=MUTED)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-2.5, 1.1)
        clean(ax)
    for ax, t in zip(fig.axes, titles):
        ax.set_title(t, fontsize=8, color=INK, pad=3)
    fig.text(0.74, 0.02, "grey: query skeleton  ·  colour: projected template", ha="center",
             fontsize=7, color=MUTED)
    fig.savefig(OUT / "stage2_projection.pdf")
    return theta


def fig_dtw(q, t):
    cq, ct = channels(q), channels(t)
    C = cost(cq["traj"], ct["traj"])
    dist, path, r = dtw(C)
    # signal shown: height of the more active wrist
    w = RWR if np.nanstd(q[:, RWR, 1]) >= np.nanstd(q[:, LWR, 1]) else LWR
    sq, st = fill(q[:, w, 1:2])[:, 0], fill(t[:, w, 1:2])[:, 0]
    n, m = len(sq), len(st)

    fig = plt.figure(figsize=(7.0, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1.25], wspace=0.35,
                          left=0.09, right=0.99, top=0.86, bottom=0.22)
    ax = fig.add_subplot(gs[0])
    ax.plot(np.arange(n), sq, color=TRAJ, lw=1.6, label=f"query ({n} frames)")
    ax.plot(np.arange(m), st, color=SHAPE, lw=1.6, label=f"template ({m} frames)")
    ax.set_xlabel("frame")
    ax.set_ylabel("wrist height (shoulder widths)")
    ax.legend(frameon=False, fontsize=7, loc="lower center")
    ax.set_title("(a) Same sign, two signers", fontsize=8, color=INK)

    ax = fig.add_subplot(gs[1])
    ax.imshow(C, cmap="Blues_r", origin="lower", aspect="auto")
    ii = np.arange(n)
    ax.plot(ii * m / n - r, ii, color=MUTED, lw=0.8, ls="--")
    ax.plot(ii * m / n + r, ii, color=MUTED, lw=0.8, ls="--")
    ax.plot(path[:, 1], path[:, 0], color=INK, lw=1.6)
    ax.set_xlim(-0.5, m - 0.5); ax.set_ylim(-0.5, n - 0.5)
    ax.set_xlabel("template frame $j$")
    ax.set_ylabel("query frame $i$")
    ax.set_title("(b) DTW path", fontsize=8, color=INK)

    ax = fig.add_subplot(gs[2])
    off = np.nanmax(st) - np.nanmin(sq) + 0.6
    ax.plot(np.arange(n), sq, color=TRAJ, lw=1.6)
    ax.plot(np.arange(m), st + off, color=SHAPE, lw=1.6)
    for i, j in path[::2]:
        ax.plot([i, j], [sq[i], st[j] + off], color=MUTED, lw=0.5, alpha=0.7)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("frame")
    ax.set_title("(c) Matched frames", fontsize=8, color=INK)
    fig.savefig(OUT / "stage2_dtw.pdf")
    return path


def fig_paths(q, t):
    cq, ct = channels(q), channels(t)
    n, m = len(q), len(t)
    flat_q = np.concatenate([cq[k] / np.sqrt(cq[k].shape[1]) for k in ("traj", "shape", "vel")], 1)
    flat_t = np.concatenate([ct[k] / np.sqrt(ct[k].shape[1]) for k in ("traj", "shape", "vel")], 1)
    paths = {"flat": dtw(cost(flat_q, flat_t))[1]}
    for k in ("traj", "shape", "vel"):
        paths[k] = dtw(cost(cq[k], ct[k]))[1]
    style = [("flat", "shared path", FLAT, "--", 1.4),
             ("traj", "trajectory", TRAJ, "-", 1.8),
             ("shape", "hand shape", SHAPE, "-", 1.8),
             ("vel", "velocity", VEL, "-", 1.4)]

    def matched(p):  # mean template frame matched to each query frame
        return np.array([p[p[:, 0] == i, 1].mean() for i in range(n)])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"wspace": 0.3})
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.17)
    a1.plot([0, n - 1], [0, m - 1], color=GRID, lw=1, zorder=0)
    for k, lab, col, ls, lw in style:
        a1.plot(paths[k][:, 0], paths[k][:, 1], color=col, ls=ls, lw=lw, label=lab)
    a1.set_xlabel("query frame"); a1.set_ylabel("matched template frame")
    a1.set_xlim(0, n - 1); a1.set_ylim(0, m - 1)
    a1.legend(frameon=False, fontsize=7, loc="upper left")
    a1.set_title("(a) Alignment paths", fontsize=8, color=INK)
    base = matched(paths["flat"])
    a2.axhline(0, color=FLAT, ls="--", lw=1.2)
    for k, lab, col, ls, lw in style[1:]:
        a2.plot(np.arange(n), matched(paths[k]) - base, color=col, lw=lw)
    a2.set_xlabel("query frame"); a2.set_ylabel("Lead/lag (frames)")
    a2.set_title("(b) Channel offsets", fontsize=8, color=INK)
    for ax in (a1, a2):
        ax.grid(color=GRID, lw=0.5)
    fig.savefig(OUT / "stage2_paths.pdf")


def main():
    qraw, qsrc, q, t = prepare()
    path = fig_dtw(q, t)
    mid = len(path) // 2
    qi, ti = path[mid]
    theta = None  # fig_projection(...) kept for reference; the report uses the pitch triplet
    fig_paths(q, t)
    print("query frames", len(q), "template frames", len(t), "yaw", theta)


if __name__ == "__main__":
    main()
