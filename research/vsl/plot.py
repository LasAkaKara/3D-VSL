"""Drawing helpers for the notebooks' worked examples (matplotlib; imported only where plots are made)."""
import os
import tempfile

import numpy as np

from .data import read_video

BODY_EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)]
HAND_EDGES = [(root + (0 if joint == 0 else finger * 4 + joint), root + finger * 4 + joint + 1)
              for root in (91, 112) for finger in range(5) for joint in range(4)]


def skeleton(ax, xy, ok=None, body='tab:green', hands='tab:orange', lw=1.5, size=6):
    """Draw a 133-joint COCO-WholeBody pose (pixels or any 2D frame) on a matplotlib axis."""
    xy = np.asarray(xy, float)
    ok = np.isfinite(xy).all(-1) & (True if ok is None else np.asarray(ok, bool))
    for edges, color in ((BODY_EDGES, body), (HAND_EDGES, hands)):
        for a, b in edges:
            if ok[a] and ok[b]:
                ax.plot(xy[[a, b], 0], xy[[a, b], 1], color=color, lw=lw)
        joints = sorted({j for e in edges for j in e if ok[j]})
        ax.scatter(xy[joints, 0], xy[joints, 1], s=size, color=color, zorder=3)


def frames(video, indices):
    """RGB frames at the given decoded frame indices of a catalogued clip (dict) or a video file path."""
    import cv2
    with tempfile.TemporaryDirectory() as tmp:
        path = video
        if isinstance(video, dict):
            path = os.path.join(tmp, 'clip.mp4')
            with open(path, 'wb') as f:
                f.write(read_video(video))
        capture, out, i = cv2.VideoCapture(str(path)), {}, 0
        want = {int(x) for x in indices}
        try:
            while len(out) < len(want):
                ok, image = capture.read()
                if not ok:
                    break
                if i in want:
                    out[i] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                i += 1
        finally:
            capture.release()
    return [out.get(int(i)) for i in indices]


def show(ax, image, title=None):
    if image is not None:
        ax.imshow(image)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)
