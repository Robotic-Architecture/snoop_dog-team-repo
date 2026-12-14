"""Red-floor-line perception, independent of ROS and motor commands."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RedLine:
    center_x: float
    far_x: float
    near_x: float
    coverage: float
    pixels: int
    corner_direction: int = 0  # -1: branch to image left, +1: right


def detect_red_line(image, min_saturation=75, min_value=45, min_pixels=100, expected_x=None):
    """Return line estimate and binary mask for an RGB frame, or None and mask.

    Parameters are starting points: real lighting and camera exposure require
    calibration. Coordinates are normalized to image width; origin is left.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('expected an RGB image with three channels')
    height, width = image.shape[:2]
    # Gaussian denoising and morphological cleanup follow a common quadruped
    # visual-patrol pipeline; LAB complements HSV under shadows and glare.
    smooth = cv2.GaussianBlur(image, (3, 3), 0)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_RGB2HSV)
    lower = cv2.inRange(hsv, (0, min_saturation, min_value), (10, 255, 255))
    upper = cv2.inRange(hsv, (170, min_saturation, min_value), (179, 255, 255))
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB)
    light, chroma_a, chroma_b = cv2.split(lab)
    lab_red = ((light >= 45) & (chroma_a >= 145) &
               (chroma_a.astype(np.int16) - chroma_b.astype(np.int16) >= 4)).astype(np.uint8) * 255
    mask = cv2.bitwise_or(cv2.bitwise_or(lower, upper), lab_red)
    top, bottom = int(height * .45), int(height * .95)
    mask[:top] = 0
    mask[bottom:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None, mask
    midpoint = (top + bottom) // 2
    candidates = []
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area < min_pixels:
            continue
        ys, xs = np.nonzero(labels == component)
        near, far = xs[ys >= midpoint], xs[ys < midpoint]
        if len(near) < min_pixels // 4 or len(far) < min_pixels // 4:
            # A visible stripe may occupy only the near or far part of the
            # image; do not declare it lost solely because it misses a band.
            if int(ys.max()) - int(ys.min()) < height * .14:
                continue
            split = float(np.median(ys))
            near, far = xs[ys >= split], xs[ys < split]
            if len(near) < min_pixels // 4 or len(far) < min_pixels // 4:
                continue
        # A long narrow stripe can have less area than a hand or red object.
        score = int(stats[component, cv2.CC_STAT_HEIGHT]) * np.sqrt(area)
        if expected_x is not None:
            score /= 1.0 + 2.0*abs(float(np.mean(near))/width - expected_x)
        candidates.append((score, component, ys, xs, near, far))
    if not candidates:
        return None, mask
    _, component, ys, xs, near, far = max(candidates, key=lambda item: item[0])
    line_mask = labels == component
    stem_x = float(np.median(near))
    left_extent = right_extent = 0.0
    wide_rows = 0
    # A corner presents a wide transverse branch above the near-field stem.
    # Ignore distant transverse marks: start a corner only when the branch
    # enters the near field, otherwise the robot turns long before the bend.
    for row in range(int(height * .68), int(height * .86)):
        columns = np.flatnonzero(line_mask[row])
        if len(columns) < 3 or columns[-1] - columns[0] < width * .14:
            continue
        wide_rows += 1
        left_extent = max(left_extent, stem_x - float(columns[0]))
        right_extent = max(right_extent, float(columns[-1]) - stem_x)
    corner = 0
    if wide_rows >= 2 and max(left_extent, right_extent) > width * .10:
        corner = -1 if left_extent > right_extent else 1
    return RedLine(float(xs.mean()/width), float(far.mean()/width),
                   float(near.mean()/width), float(len(xs)/((bottom-top)*width)), len(xs), corner), mask
