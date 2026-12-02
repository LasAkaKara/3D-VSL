"""Video/landmark preview from exact accepted live frames, without pose inference."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import cv2
from processing import ClipError, atomic_json
from retrieval_core.observations import observation_masks

BODY = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)]
HANDS = [(root+(0 if joint == 0 else finger*4+joint), root+finger*4+joint+1)
         for root in (91, 112) for finger in range(5) for joint in range(4)]


def draw_pose(image, kp, score, config):
    result = image.copy()
    _, valid, _, _ = observation_masks(kp[None], score[None], np.array([image.shape[1], image.shape[0]]), config)
    valid = valid[0] & np.isfinite(kp).all(-1)
    for edges, color in ((BODY, (180, 255, 120)), (HANDS, (100, 215, 255))):
        for a, b in edges:
            if valid[a] and valid[b]:
                cv2.line(result, tuple(kp[a].astype(int)), tuple(kp[b].astype(int)), color, 2, cv2.LINE_AA)
        for joint in {joint for edge in edges for joint in edge}:
            if valid[joint]:
                cv2.circle(result, tuple(kp[joint].astype(int)), 2, color, -1, cv2.LINE_AA)
    return result


def save_pose_preview(path, native, config, *, pad_to_even=False):
    points = native['kp']
    _, mask, _, _ = observation_masks(points, native['score'], native['wh'], config)
    visible = mask[..., None] & np.isfinite(points)
    pose = points.astype(object); pose[~np.broadcast_to(visible, points.shape)] = None
    wh = [int(value + value % 2) if pad_to_even else int(value) for value in native['wh']]
    times = native['timestamps'] - native['timestamps'][0]
    atomic_json(path, {'timestamps': times.tolist(), 'wh': wh, 'kp': pose.tolist()})


def make_preview(directory, native, config):
    directory = Path(directory)
    save_pose_preview(directory / 'pose.json', native, config, pad_to_even=True)
    times = native['timestamps'] - native['timestamps'][0]
    frames = directory / 'frames'
    if not frames.is_dir():
        return False
    if len(times) < 2 or not (np.diff(times) > 0).all():
        raise ClipError('Capture timestamps do not support video replay.')
    duration = np.r_[np.diff(times), np.median(np.diff(times))]
    entries = ['ffconcat version 1.0']
    for index, delta in enumerate(duration):
        filename = f'{index:05d}.jpg'
        if not (frames / filename).is_file():
            raise ClipError('Capture video is incomplete. Make a new capture.')
        entries.extend([f'file {filename}', 'option framerate 1000', f'duration {delta:.9f}'])
    # Hold the final frame for one sampling interval, keeping earlier PTS intact.
    entries.extend([f'file {len(times)-1:05d}.jpg', 'option framerate 1000'])
    (frames / 'input.ffconcat').write_text('\n'.join(entries)+'\n')
    try:
        # B-frames can shorten MP4's declared duration below its final VFR timestamps.
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-threads', '1', '-f', 'concat', '-safe', '0',
            '-i', str(frames / 'input.ffconcat'), '-an', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
            '-c:v', 'libx264', '-threads', '1', '-filter_threads', '1', '-preset', 'veryfast', '-crf', '23', '-bf', '0',
            '-pix_fmt', 'yuv420p', '-fps_mode', 'vfr', '-enc_time_base', '1:1000',
            '-video_track_timescale', '1000', '-movflags', '+faststart', str(directory / 'preview.partial.mp4')],
            check=True, capture_output=True, timeout=45)
        (directory / 'preview.partial.mp4').replace(directory / 'preview.mp4')
    except (OSError, subprocess.SubprocessError):
        (directory / 'preview.partial.mp4').unlink(missing_ok=True)
        raise ClipError('Could not encode captured video. Skeleton and matching data are preserved.') from None
    shutil.rmtree(frames)
    return True
