"""Same-shot floor motion and offline aggregation of registered camera fits."""

import cv2
import numpy as np

from .calibration import transform


def floor_mask(shape, image_to_court, boxes, court):
    height, width = shape
    if image_to_court is None:
        return np.zeros(shape, np.uint8)
    y, x = np.ogrid[:height, :width]
    h = image_to_court
    u, v, z = [row[0]*x+row[1]*y+row[2] for row in h]
    sign = np.sign(h[2] @ [width/2, .65*height, 1])
    with np.errstate(divide='ignore', invalid='ignore'):
        xx, yy = u/z, v/z
    valid = ((z*sign > 0) & (xx > .18) & (yy > .18) &
             (xx < court['length_m']-.18) & (yy < court['width_m']-.18))
    mask = cv2.erode(valid.astype(np.uint8)*255, np.ones((9, 9), np.uint8))
    return exclude_obstructions(mask, boxes)


def exclude_obstructions(mask, boxes):
    height = mask.shape[0]
    mask[:round(.20*height)] = 0
    mask[round(.85*height):] = 0
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(mask, (round(x1)-12, round(y1)-12),
                      (round(x2)+12, round(y2)+12), 0, -1)
    return mask


def track_floor(before, after, before_mask, after_mask):
    """Estimate image-to-image motion from inliers on the floor."""
    height, width = before.shape
    first = cv2.goodFeaturesToTrack(before, 210, .012, 9, mask=before_mask, blockSize=7)
    if first is None or len(first) < 20:
        return None, None, None
    second, ok, error = cv2.calcOpticalFlowPyrLK(before, after, first, None)
    if second is None:
        return None, None, None
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, second, None)
    if back is None:
        return None, None, None
    keep = ok.ravel().astype(bool) & back_ok.ravel().astype(bool) & (error.ravel() < 20)
    keep &= np.linalg.norm(first[:, 0]-back[:, 0], axis=1) < .65
    a, b = first[keep, 0], second[keep, 0]
    x, y = np.rint(b).astype(int).T
    good = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    good[good] = after_mask[y[good], x[good]] > 0
    a, b = a[good], b[good]
    if len(a) < 20:
        return None, None, None
    motion, mask = cv2.findHomography(a, b, cv2.RANSAC, 1.)
    if motion is None or np.linalg.matrix_rank(motion) != 3 or mask.mean() < .65:
        return None, None, None
    safe = mask.ravel().astype(bool)
    a, b = a[safe], b[safe]
    if len(a) < 20 or cv2.contourArea(cv2.convexHull(a)) < .017*width*height:
        return None, None, None
    return motion, a, b


def aggregate_cameras(keys, motions, width, height, radius):
    """Bring neighboring fits into each target image before taking a robust median.

    A missing motion edge breaks the chain. The centre of the temporal window
    keeps more weight, so a moving view does not snap to a distant keyframe.
    """
    probes = np.array([(x*width, y*height) for x in (.15, .32, .50, .68, .85)
                       for y in (.53, .62, .72, .82)])
    out, support = [], []
    for center, own in enumerate(keys):
        anchors = [(center, transform(probes, own))] if own is not None else []
        for direction in (-1, 1):
            warp = np.eye(3)
            for distance in range(1, radius+1):
                index = center+direction*distance
                if index < 0 or index >= len(keys):
                    break
                motion = motions[index if direction == 1 else index+1]
                if motion is None:
                    break
                warp = (motion if direction == 1 else np.linalg.inv(motion))@warp
                if keys[index] is not None:
                    anchors.append((index, transform(probes, keys[index]@warp)))
        anchors = [(index, xy) for index, xy in anchors if np.isfinite(xy).all()
                   and np.max(np.abs(xy)) < 150]
        if not anchors:
            out.append(None)
            support.append([])
            continue
        values = np.stack([xy for _, xy in anchors])
        center_xy = np.median(values, axis=0)
        disagreement = np.median(np.linalg.norm(values-center_xy, axis=2), axis=1)
        distances = np.array([abs(center-i) for i, _ in anchors])
        weight = np.exp(-.5*(distances/max(radius*.58, 1))**2)
        weight *= np.minimum(1., .22/np.maximum(disagreement, 1e-8))
        xy = np.average(values, axis=0, weights=weight)
        matrix, _ = cv2.findHomography(probes, xy, method=0)
        # Preserve the supported fit if refitting creates a poor approximation.
        if matrix is None or np.max(np.linalg.norm(transform(probes, matrix)-xy, axis=1)) > .24:
            nearest = int(np.argmin(disagreement+.008*distances))
            matrix, _ = cv2.findHomography(probes, values[nearest], method=0)
        out.append(matrix)
        support.append([index for index, _ in anchors] if matrix is not None else [])
    return out, support
