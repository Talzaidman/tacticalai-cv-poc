"""Refine a floor camera pose using SAM3 backboard regions and image edges."""

from itertools import product

import cv2
import numpy as np
from scipy.optimize import least_squares

from .calibration import transform


def backboard_corners(image, box, expected=None):
    """Find the painted outer border. Return TL, TR, BR, BL in image pixels."""
    x, y, right, bottom = map(float, box)
    width, height = right-x, bottom-y
    if min(width, height) < 36:
        return None
    left, top = max(0, int(x-.15*width)), max(0, int(y-.15*height))
    roi = image[top:min(image.shape[0], round(bottom+.15*height)),
                left:min(image.shape[1], round(right+.15*width))]
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 145)
    lines = cv2.HoughLinesP(edges, 1, np.pi/360, 24,
                           minLineLength=round(.36*min(width, height)), maxLineGap=12)
    if lines is None:
        return None
    groups = [[] for _ in range(4)]
    for segment in lines[:, 0].astype(float):
        a, b = segment.reshape(2, 2)
        delta = b-a
        length = np.linalg.norm(delta)
        mid = ((a+b)/2 + [left-x, top-y])/[width, height]
        line = np.cross([*a, 1], [*b, 1])/length
        if abs(delta[0]) < .19*abs(delta[1]):
            axis = 0
            choices = ((3, .08, -.13, .31), (1, .92, .69, 1.12))
        elif abs(delta[1]) < .42*abs(delta[0]):
            axis = 1
            choices = ((0, .10, -.15, .29), (2, .86, .66, 1.11))
        else:
            continue
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        for slot, expected_center, low, high in choices:
            if low <= mid[axis] <= high:
                bright = float(np.mean(gray[np.rint(np.linspace(a[1], b[1], 15)).astype(int),
                                            np.rint(np.linspace(a[0], b[0], 15)).astype(int)]))
                merit = length/min(width, height) + bright/340 - .95*abs(mid[axis]-expected_center)
                groups[slot].append((merit, line, lo, hi, 1-axis))
    if not all(groups):
        return None
    groups = [sorted(group, key=lambda edge: edge[0], reverse=True)[:4] for group in groups]
    best = None
    for candidate in product(*groups):
        lines = [edge[1] for edge in candidate]
        homogeneous = np.cross(np.roll(lines, 1, axis=0), lines)
        if np.any(abs(homogeneous[:, 2]) < .5):
            continue
        points = homogeneous[:, :2]/homogeneous[:, 2, None]
        scaled = (points+[left-x, top-y])/[width, height]
        if scaled.min() < -.13 or scaled.max() > 1.15:
            continue
        lengths = np.linalg.norm(np.roll(scaled, -1, axis=0)-scaled, axis=1)
        if lengths.min() < .59 or lengths.max() > 1.22 or not cv2.isContourConvex(points.astype('float32')):
            continue
        across = points[[1, 2]]-points[[0, 3]]
        slopes = across[:, 1]/across[:, 0]
        vertical = points[[3, 2]]-points[[0, 1]]
        if abs(slopes[0]-slopes[1]) > .15 or np.ptp(vertical[:, 0]/vertical[:, 1]) > .14:
            continue
        slope_cost = 0.
        if expected is not None:
            across_prior = expected[[1, 2]]-expected[[0, 3]]
            expected_slope = across_prior[:, 1]/across_prior[:, 0]
            if np.max(abs(slopes-expected_slope)) > .23:
                continue
            slope_cost = .9*sum(abs(slopes-expected_slope))
        extensions = []
        for i, (_, _, low, high, axis) in enumerate(candidate):
            endpoints = np.sort(points[[i, (i+1) % 4], axis])
            extension = max(0., low[axis]-endpoints[0])+max(0., endpoints[1]-high[axis])
            extensions.append(extension/min(width, height))
        if max(extensions) > .46:
            continue
        score = sum(edge[0] for edge in candidate)-sum(extensions)-slope_cost
        if best is None or score > best[0]:
            best = score, points+[left, top]
    return None if best is None else best[1]


def board_geometry(length, width, up):
    """World coordinates of the painted stripe centres, in court metres."""
    worlds = []
    for x in (1.2, length-1.2):
        worlds.append(np.array([[x, width/2+dy, up*z]
                                for dy, z in ((-.875, 3.925), (.875, 3.925),
                                              (.875, 2.925), (-.875, 2.925))]))
    return worlds


def _project(points, rotation, translation, intrinsic):
    camera = points @ rotation.T+translation
    image = camera @ intrinsic.T
    return image[:, :2]/image[:, 2, None], camera[:, 2]


def refine_with_backboard(image, calibration, floor_h, detections, court):
    """Fit one camera to the observed board and a prior from the saved floor fit."""
    camera = (calibration.get('evidence') or {}).get('camera') or {}
    if camera.get('rotation') is None or camera.get('reason') is not None:
        return None, {'reason': 'no_camera_pose'}
    height, width = image.shape[:2]
    intrinsic = np.diag([width/960, height/540, 1.]) @ np.asarray(camera['intrinsic'])
    rotation = np.asarray(camera['rotation'])
    translation = np.asarray(camera['translation_cm'])/100
    up = np.sign((-rotation.T @ translation)[2])
    matches = []
    for end, world in zip(('left', 'right'),
                          board_geometry(court['length_m'], court['width_m'], up)):
        projected, depth = _project(world, rotation, translation, intrinsic)
        if min(depth) <= 0:
            continue
        if projected[[0, 3], 0].mean() > projected[[1, 2], 0].mean():
            world, projected = world[[1, 0, 3, 2]], projected[[1, 0, 3, 2]]
        for detection in detections:
            if detection['kind'] != 'backboard':
                continue
            box = np.asarray(detection['bbox_xyxy'])
            if np.any(box[:2] < 2) or np.any(box[2:] > [width-2, height-2]):
                continue
            distance = np.linalg.norm(projected.mean(axis=0)-(box[:2]+box[2:])/2)
            if distance <= .68*np.linalg.norm(box[2:]-box[:2]):
                matches.append((end, world, projected, detection))
    if len(matches) != 1:
        return None, {'reason': 'board_missing_or_ambiguous'}
    end, world, seed, detection = matches[0]
    measured = backboard_corners(image, detection['bbox_xyxy'], expected=seed)
    if measured is None:
        return None, {'reason': 'board_edges_unsupported'}
    evidence = dict(basket_end=end, board_corners_px=measured.tolist(),
                    prior_board_corners_px=seed.tolist(), board_confidence=detection['confidence'])
    probes = np.array([(x*width, y*height) for x in (.17, .39, .61, .83)
                       for y in (.53, .65, .77, .85)])
    ground = transform(probes, floor_h)
    inside = ((ground >= .1) &
              (ground <= [court['length_m']-.1, court['width_m']-.1])).all(axis=1)
    probes, ground = probes[inside], ground[inside]
    if len(probes) < 6:
        return None, dict(evidence, reason='weak_floor_prior')
    floor_world = np.column_stack((ground, np.zeros(len(probes))))
    objects = np.vstack((world, floor_world))
    target = np.vstack((measured, probes))
    prior = np.r_[cv2.Rodrigues(rotation)[0].ravel(), translation, 0., 0., 0.]

    def model(parameters):
        k = intrinsic.copy()
        k[0, 0] *= np.exp(parameters[6])
        k[1, 1] *= np.exp(parameters[6])
        k[:2, 2] += parameters[7:] * [width, height]
        return cv2.Rodrigues(parameters[:3])[0], parameters[3:6], k

    def residual(parameters):
        projected, _ = _project(objects, *model(parameters))
        return np.r_[(projected-target).ravel(), parameters[6:] * [17., 32., 32.]]

    bounds = np.array([np.inf]*6 + [.52, .14, .22])
    fit = least_squares(residual, prior, bounds=(-bounds, bounds), x_scale='jac',
                        loss='soft_l1', f_scale=4*width/960, max_nfev=100)
    adjusted, trans, adjusted_k = model(fit.x)
    estimated, depth = _project(objects, adjusted, trans, adjusted_k)
    candidate = np.linalg.inv(adjusted_k @ np.column_stack((adjusted[:, :2], trans)))
    board_before = float(np.mean(np.linalg.norm(seed-measured, axis=1)))
    board_after = float(np.mean(np.linalg.norm(estimated[:4]-measured, axis=1)))
    displacement = np.linalg.norm(transform(probes, candidate)-ground, axis=1)
    evidence.update(board_error_before_px=board_before, board_error_after_px=board_after,
                    floor_change_p90_m=float(np.percentile(displacement, 90)))
    if (not fit.success or min(depth) <= 0 or not np.isfinite(candidate).all()
            or board_after > .82*board_before or board_after > 18*width/1920
            or np.percentile(displacement, 90) > .65):
        return None, dict(evidence, reason='joint_fit_failed_quality_gate')
    return candidate, dict(evidence, reason=None)
