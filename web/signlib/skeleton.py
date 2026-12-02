"""COCO-WholeBody (133 keypoints) indices used by the descriptor."""
import numpy as np

BODY = [5, 6, 7, 8, 9, 10]  # shoulders, elbows, wrists
WRISTS = [9, 10]
HAND_ROOTS = [91, 112]
HAND_MCP = [92, 96, 100, 104, 108, 113, 117, 121, 125, 129]
HAND_TIPS = [95, 99, 103, 107, 111, 116, 120, 124, 128, 132]
TRAJECTORY_JOINTS = BODY + HAND_TIPS
SHAPE_JOINTS = [HAND_MCP[:5] + HAND_TIPS[:5], HAND_MCP[5:] + HAND_TIPS[5:]]
ANCHORS = [0, 1, 2, 3, 4, 5, 6, 11, 12]  # nose, eyes, ears, shoulders, hips
KEEP = np.r_[np.arange(13), np.arange(91, 133)]  # joints stored for 3D templates: body + both hands
VIEWS = ('front', 'left', 'right')
