"""CPU renderer for a perspective court and its synchronized broadcast inset."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .court import BASKET_OFFSET_M, floor_lines


COURT = dict(length_m=28., width_m=15., key_depth_m=5.8, key_width_m=4.9)
WIDTH, HEIGHT = 1600, 900
STAGE = (44, 190, 1054, 594)
BROADCAST = (1130, 247, 426, 240)
TRAIL_SECONDS = .72


def color(value):
    return tuple(bytes.fromhex(value)[::-1])


INK, PAPER, MUTED = map(color, ('10171f', 'f1f5f5', 'a9b7c1'))
PANEL, LINE = map(color, ('141d26', '303f4d'))
GOLD = color('ffdc86')
CAMERA_VIEW = color('d0f889')
TEAM = {'A': color('58e4ef'), 'B': color('ff829d'), None: color('d2dbe3')}


def mix(first, second, weight):
    return tuple(round(a*(1-weight)+b*weight) for a, b in zip(first, second))


@lru_cache(maxsize=64)
def font(size, bold):
    candidates = (
        Path('C:/Windows/Fonts') / ('segoeuib.ttf' if bold else 'segoeui.ttf'),
        Path('/usr/share/fonts/truetype/dejavu') /
        ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=512)
def glyph(value, size, bold):
    face = font(size, bold)
    x, y, right, bottom = face.getbbox(value, anchor='lt')
    mask = Image.new('L', (max(1, right-x), max(1, bottom-y)))
    ImageDraw.Draw(mask).text((-x, -y), value, font=face, fill=255, anchor='lt')
    return np.asarray(mask, dtype=np.float32)[..., None] / 255


def label(image, value, x, y, size, fill=PAPER, *, bold=False, align='left'):
    alpha = glyph(value, size, bold)
    height, width = alpha.shape[:2]
    if align == 'center':
        x -= width//2
    elif align == 'right':
        x -= width
    left, top = max(0, x), max(0, y)
    right, bottom = min(x+width, image.shape[1]), min(y+height, image.shape[0])
    if left >= right or top >= bottom:
        return
    area = image[top:bottom, left:right]
    alpha = alpha[top-y:bottom-y, left-x:right-x]
    area[:] = area*(1-alpha) + np.asarray(fill)*alpha


def stroke(image, points, fill, thickness=1, closed=False):
    pixels = np.rint(np.asarray(points)*16).astype(np.int32)
    cv2.polylines(image, [pixels], closed, fill, thickness, cv2.LINE_AA, shift=4)


def polygon(image, points, fill):
    pixels = np.rint(np.asarray(points)*16).astype(np.int32)
    cv2.fillConvexPoly(image, pixels, fill, cv2.LINE_AA, shift=4)


def floor_rect(x1, y1, x2, y2, z=0):
    return np.array([(x1, y1, z), (x2, y1, z), (x2, y2, z), (x1, y2, z)])


def floor_point(xy):
    return (*xy, 0.)


def floor_polyline(xy):
    return np.column_stack((xy, np.zeros(len(xy))))


ANGLES = np.linspace(0, 2*np.pi, 41)
UNIT_RING = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
DECK = floor_rect(-1.3, -.84, 29.3, 15.84)
BEAM = floor_rect(-1.3, -.84, 29.3, 15.84, -.65)
SUBJECT = np.vstack((DECK, BEAM, [(1.2, 6.6, 3.95), (1.2, 8.4, 3.95),
                                (26.8, 6.6, 3.95), (26.8, 8.4, 3.95)]))


def ring(x, y, z, radius, width=None):
    xy = UNIT_RING * [radius, radius if width is None else width] + [x, y]
    return np.column_stack((xy, np.full(len(xy), z)))


@dataclass(frozen=True)
class Track:
    key: str
    label: str
    xy: tuple[float, float]
    team: str | None
    footpoint: tuple[float, float] | None

    @property
    def color(self):
        return TEAM[self.team]

    @property
    def scene_xy(self):
        # The 2D minimap puts court +Y down. The virtual camera sees scene +Y up.
        return self.xy[0], COURT['width_m']-self.xy[1]


@dataclass(frozen=True)
class ReplayFrame:
    shot: int | None
    tracks: tuple[Track, ...]
    controller: Track | None
    camera_view: tuple[tuple[float, float], ...] | None = None


def camera_view_on_court(image_to_court, width, height):
    """Return the in-frame floor polygon in court meters, or None without calibration."""
    if image_to_court is None:
        return None
    matrix = np.asarray(image_to_court, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return None
    try:
        court_to_image = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None

    # The bottom center is on the floor side of the horizon in the broadcast view.
    floor_side = matrix[2] @ [(width-1)/2, height-1, 1]
    if floor_side == 0 or not np.isfinite(court_to_image).all():
        return None
    u, v, depth = np.sign(floor_side)*court_to_image
    # Clip in court space so a horizon inside the image cannot send corners to infinity.
    points = list(floor_rect(0, 0, COURT['length_m'], COURT['width_m']))
    points = [np.array([x, y, 1.]) for x, y, _ in points]
    for plane in (u, (width-1)*depth-u, v, (height-1)*depth-v):
        clipped = []
        for start, end in zip(points[-1:]+points[:-1], points):
            a, b = plane @ start, plane @ end
            if (a < 0) != (b < 0):
                clipped.append(start + (end-start)*(a/(a-b)))
            if b >= 0:
                clipped.append(end)
        points = clipped
    return tuple((float(x), float(y)) for x, y, _ in points) if len(points) >= 3 else ()


def valid_point(value):
    if value is None or len(value) != 2 or not np.isfinite(value).all():
        return None
    return tuple(value)


def replay_frame(row, image_size=None):
    """Use exported display coordinates. Explicitly missing projections stay absent."""
    tracks = []
    handler = row.get('possession') or {}
    controller = None
    if row.get('image_to_court_h') is not None:
        for item in row['tracks']:
            xy = valid_point(item.get('minimap_xy_m', item.get('court_xy_m')))
            track_id = item.get('track_id')
            if item.get('court_region') != 'inside' or xy is None or track_id is None:
                continue
            if not (0 <= xy[0] <= COURT['length_m'] and 0 <= xy[1] <= COURT['width_m']):
                continue
            if item.get('shown_on_minimap') is False or item.get('display_on_video') is False:
                continue
            if item.get('role_source') == 'manual_visual_review':
                team = None
            else:
                team = item.get('team_id')
            key = item.get('identity_segment_id') or item.get('player_id') or str(track_id)
            track = Track(key, f'T{track_id}', xy, team if team in TEAM else None,
                          valid_point(item.get('footpoint_image_xy')))
            tracks.append(track)
            if handler.get('status') in ('estimated_control', 'estimated_control_continuity'):
                handler_key = handler.get('controller_identity_segment_id')
                if handler_key is None:
                    handler_key = handler.get('controller_person_id')
                if handler_key is None:
                    matches = handler.get('controller_track_id') == track_id
                else:
                    matches = handler_key in (key, item.get('player_id'))
                if matches and handler.get('current_player_box_observed') is not False:
                    controller = track
    view = None if image_size is None else camera_view_on_court(
        row.get('image_to_court_h'), *image_size)
    return ReplayFrame((row.get('calibration') or {}).get('shot'), tuple(tracks), controller, view)


class Camera:
    """Perspective camera using court metres as world units."""

    def __init__(self, azimuth, elevation):
        azimuth, elevation = np.radians((azimuth, elevation))
        self.right = np.array([np.cos(azimuth), np.sin(azimuth), 0.])
        offset = np.array([np.sin(azimuth)*np.cos(elevation),
                           -np.cos(azimuth)*np.cos(elevation), np.sin(elevation)])
        self.forward = -offset
        self.up = np.cross(self.right, self.forward)
        self.axes = np.stack((self.right, -self.up), axis=1)
        self.position = np.array([14., 7.5, .32])+41*offset
        self.center = np.zeros(2)
        self.focal = 1110.
        bounds = self.project(SUBJECT)
        low, high = bounds.min(axis=0), bounds.max(axis=0)
        safe_size = np.array([STAGE[2]-48, STAGE[3]-76])
        scale = min(1., *(safe_size/(high-low)))
        self.focal *= scale
        self.center = np.array([STAGE[2]/2, 315]) - scale*(low+high)/2

    def depth(self, point):
        return (point-self.position) @ self.forward

    def project(self, points):
        relative = np.asarray(points) - self.position
        depth = relative @ self.forward
        screen = relative @ self.axes
        return self.center + screen * (self.focal / depth[..., None])


def camera_at(progress):
    """Hold a true overhead view between two perspective poses."""
    poses = ((0., -24., 36.), (.19, -14., 53.), (.39, 0., 90.),
             (.60, 0., 90.), (.85, 17., 49.), (1., 24., 39.))
    for (start, az0, el0), (end, az1, el1) in zip(poses, poses[1:]):
        if progress <= end:
            u = (progress-start)/(end-start)
            eased = u*u*(3-2*u)
            elevation = el0+(el1-el0)*eased
            return Camera(az0+(az1-az0)*eased, elevation), elevation
    raise ValueError('Replay progress must be within the clip')


def wood_texture():
    """Procedural plank grain in court coordinates."""
    width, height = 1120, 600
    rng = np.random.default_rng(28)
    texture = np.empty((height, width, 3), dtype=np.uint8)
    base = np.array(color('846548'), dtype=np.int16)
    for row in range(0, height, 9):
        edges = [-int(rng.integers(0, 130)), *range(140, width, 170), width]
        edges[1:-1] = [edge+int(rng.integers(-42, 42)) for edge in edges[1:-1]]
        for left, right in zip(edges, edges[1:]):
            x1, x2, y2 = max(0, left), right, min(height, row+9)
            grain = rng.normal(0, .9, (y2-row, x2-x1, 1))
            tone = base + rng.integers(-10, 11) + rng.integers(-4, 5, (y2-row, 1, 1))
            texture[row:y2, x1:x2] = np.clip(tone+grain, 0, 255).astype(np.uint8)
            cv2.line(texture, (x1, row), (x2-1, row), color('614b39'), 1)
            cv2.line(texture, (x1, row), (x1, y2-1), color('68513b'), 1)
    shade_y, shade_x = np.ogrid[-1:1:height*1j, -1:1:width*1j]
    light = 1.10 - .17*shade_y**2 - .08*shade_x**2
    texture = (texture*light[..., None]).astype(np.uint8)
    paint = texture.copy()
    depth, lane = COURT['key_depth_m'], COURT['key_width_m']
    low, high = (15.-lane)/2, (15.+lane)/2
    for x1, x2 in ((0., depth), (28.-depth, 28.)):
        cv2.rectangle(paint, (round(x1*40), round(low*40)),
                      (round(x2*40), round(high*40)), color('283c49'), -1)
    cv2.circle(paint, (width//2, height//2), 72, color('374958'), -1, cv2.LINE_AA)
    texture = cv2.addWeighted(texture, .47, paint, .53, 0)
    return texture


def court_background():
    width, height = STAGE[2:]
    ys, xs = np.ogrid[-1:1:height*1j, -1:1:width*1j]
    light = np.maximum(0, 1-.72*xs**2 - .80*ys**2)[..., None]
    background = (np.array(INK)+light*np.array([15, 12, 9])).astype(np.uint8)
    background[42:-25:19, 25:-21:19] = color('29404a')
    return background


def draw_hoop(scene, camera, sign):
    """Illustrative hardware in fixed court coordinates."""
    base = 0. if sign == 1 else 28.
    board_x, rim_x = base+1.2*sign, base+BASKET_OFFSET_M*sign
    back = base-1.04*sign
    project = camera.project
    support = [(back, 7.5, -.12), (back, 7.5, 2.68),
               (board_x, 7.5, 3.48)]
    stroke(scene, project(support), color('536373'), 5)
    stroke(scene, project(support), color('899ba5'), 2)
    board = [(board_x, 6.60, 2.90), (board_x, 8.40, 2.90),
             (board_x, 8.40, 3.95), (board_x, 6.60, 3.95)]
    polygon(scene, project(board), color('445b68'))
    stroke(scene, project(board), color('c1d1d7'), 1, closed=True)
    inner = [(board_x, 7.22, 3.02), (board_x, 7.78, 3.02),
             (board_x, 7.78, 3.48), (board_x, 7.22, 3.48)]
    stroke(scene, project(inner), color('c1d1d7'), 1, closed=True)
    for u, v in UNIT_RING[::5]:
        stroke(scene, project([(rim_x+.23*u, 7.5+.23*v, 3.05),
                               (rim_x+.13*u, 7.5+.13*v, 2.69)]), color('c1d1d7'))
    stroke(scene, project(ring(rim_x, 7.5, 3.05, .24)), color('ffa071'), 2)


class CourtRenderer:
    def __init__(self, title, width, height, fps):
        scale = min(BROADCAST[2]/width, BROADCAST[3]/height)
        self.broadcast_size = (min(BROADCAST[2], round(width*scale)),
                               min(BROADCAST[3], round(height*scale)))
        self.source_scale = (self.broadcast_size[0]/width, self.broadcast_size[1]/height)
        self.broadcast_offset = tuple((extent-size)//2 for extent, size in
                                      zip(BROADCAST[2:], self.broadcast_size))
        self.lines = [floor_polyline(line) for line in floor_lines(COURT)]
        self.texture = wood_texture()
        self.stage_background = court_background()
        self.trail_length = max(2, round(fps*TRAIL_SECONDS))
        self.trails = {}
        self.shot = None
        self.background = self.make_background(title)

    def make_background(self, title):
        frame = np.full((HEIGHT, WIDTH, 3), INK, dtype=np.uint8)
        accent = TEAM['A']
        # The brand mark abstracts the corner of a basketball lane.
        stroke(frame, [(47, 58), (47, 43), (65, 43)], accent, 3)
        stroke(frame, [(54, 63), (54, 50), (72, 50)], accent, 3)
        label(frame, 'TACTICALAI', 83, 41, 19, accent, bold=True)
        label(frame, 'Court vision', 42, 78, 63, bold=True)
        label(frame, 'Broadcast tracking in 3D', 47, 151, 20, MUTED)
        label(frame, title, 1555, 106, 29, bold=True, align='right')
        label(frame, 'Offline CV replay', 1555, 150, 18, MUTED, align='right')
        cv2.rectangle(frame, (43, 189), (1098, 784), LINE, 1, cv2.LINE_AA)
        label(frame, 'Broadcast', 1130, 207, 23, bold=True)
        label(frame, 'SYNCED', 1556, 212, 13, accent, bold=True, align='right')
        cv2.rectangle(frame, (1129, 246), (1556, 487), LINE, 1, cv2.LINE_AA)
        cv2.line(frame, (1130, 519), (1556, 519), LINE, 1, cv2.LINE_AA)
        label(frame, 'Court markers', 1130, 542, 23, bold=True)
        for x, y, fill, name in ((1137, 591, TEAM['A'], 'Group A'),
                                 (1350, 591, TEAM['B'], 'Group B'),
                                 (1137, 628, TEAM[None], 'Unassigned'),
                                 (1350, 628, GOLD, 'Estimated handler')):
            cv2.circle(frame, (x, y), 6, fill, 2 if fill == GOLD else -1, cv2.LINE_AA)
            label(frame, name, x+16, y-9, 17, MUTED)
        label(frame, 'Labels show tracker IDs.', 1130, 668, 16, MUTED)
        label(frame, 'Positions use estimated floor contact.', 1130, 693, 16, MUTED)
        cv2.line(frame, (1130, 729), (1556, 729), LINE, 1, cv2.LINE_AA)
        label(frame, 'TRACKS ON MAP', 1130, 750, 14, MUTED, bold=True)
        return frame

    def draw_court(self, scene, camera, camera_view):
        project = camera.project
        cv2.ellipse(scene, (527, 507), (408, 46), 0, 0, 360, color('121a21'), -1,
                    cv2.LINE_AA)
        top, bottom = project(DECK), project(BEAM)
        for i, j in ((2, 3), (1, 2), (3, 0), (0, 1)):
            # Only outward-facing walls are visible from this camera.
            outward = DECK[i]-DECK[j]
            outward = np.array([-outward[1], outward[0], 0.])
            if (camera.position-DECK[i]) @ outward > 0:
                polygon(scene, [top[i], top[j], bottom[j], bottom[i]], color('243441'))
                stroke(scene, [bottom[i], bottom[j]], color('438797'), 2)
        polygon(scene, top, color('24303b'))
        stroke(scene, top, color('708591'), 1, closed=True)
        texture_height, texture_width = self.texture.shape[:2]
        uv = np.array([[0, 0], [texture_width-1, 0], [texture_width-1, texture_height-1],
                       [0, texture_height-1]], dtype=np.float32)
        target = project(floor_rect(0, 0, 28, 15))
        matrix = cv2.getPerspectiveTransform(uv, target.astype(np.float32))
        cv2.warpPerspective(self.texture, matrix, STAGE[2:], dst=scene,
                            borderMode=cv2.BORDER_TRANSPARENT)
        view_pixels = None
        if camera_view:
            xy = [(x, COURT['width_m']-y) for x, y in camera_view]
            view_pixels = project(floor_polyline(xy))
            overlay = scene.copy()
            polygon(overlay, view_pixels, CAMERA_VIEW)
            cv2.addWeighted(overlay, .25, scene, .75, 0, dst=scene)
        for line in self.lines:
            stroke(scene, project(line), color('e1c8aa'), 2)
        for x, sign in ((BASKET_OFFSET_M, 1), (28.-BASKET_OFFSET_M, -1)):
            theta = np.linspace(-np.pi/2, np.pi/2, 21)
            arc = np.column_stack((x+sign*1.30*np.cos(theta),
                                   7.5+1.30*np.sin(theta), np.full(len(theta), .001)))
            stroke(scene, project(arc), color('dfc3a6'))
        if view_pixels is not None:
            stroke(scene, view_pixels, CAMERA_VIEW, 2, closed=True)

    def update_trails(self, frame):
        if frame.shot != self.shot:
            self.trails.clear()
            self.shot = frame.shot
        self.trails = {track.key: self.trails.get(track.key, deque(maxlen=self.trail_length))
                       for track in frame.tracks}
        for track in frame.tracks:
            history = self.trails[track.key]
            x, y = track.scene_xy
            if history and np.hypot(x-history[-1][0], y-history[-1][1]) > .85:
                history.clear()
            history.append((x, y))

    def draw_trails(self, scene, camera, frame):
        for track in frame.tracks:
            history = self.trails[track.key]
            if len(history) < 2:
                continue
            pixels = camera.project(floor_polyline(history))
            # Blend older parts into the floor and keep the most recent movement bright.
            edges = np.unique(np.linspace(0, len(pixels)-1, 5).astype(int))
            for left, right in zip(edges[:-1], edges[1:]):
                opacity = .63 - .46*(len(pixels)-1-right)/self.trail_length
                stroke(scene, pixels[left:right+1], mix(color('8b6b50'), track.color, opacity), 2)

    def draw_track(self, scene, camera, track, controller, tick):
        x, y = track.scene_xy
        project = camera.project
        if track is controller:
            radius = .77 + .12*np.sin(tick*8)
            stroke(scene, project(ring(x, y, .016, radius)), GOLD, 2, closed=True)
            stroke(scene, project(ring(x, y, .016, radius+.16)), color('b99254'), 1,
                   closed=True)
        polygon(scene, project(ring(x+.10, y+.15, .02, .43)), color('544e45'))
        polygon(scene, project(ring(x, y, .02, .30)), mix(INK, track.color, .60))
        polygon(scene, project(ring(x, y, .32, .30)), track.color)
        top, tag = project([(x, y, .32), (x, y, 1.14)])
        bx, by = np.rint(tag).astype(int)
        by = min(by, round(top[1])-19)
        stroke(scene, [top, (bx, by+9)], track.color, 2)
        name_width = glyph(track.label, 13, True).shape[1]
        half = max(14, name_width//2+6)
        cv2.rectangle(scene, (bx-half, by-10), (bx+half, by+10), INK, -1)
        cv2.rectangle(scene, (bx-half, by-10), (bx+half, by+10),
                      GOLD if track is controller else track.color, 1, cv2.LINE_AA)
        label(scene, track.label, bx, by-5, 13, track.color, bold=True, align='center')

    def draw_broadcast(self, output, image, frame):
        x, y, width, height = BROADCAST
        view = output[y:y+height, x:x+width]
        view[:] = PANEL
        left, top = self.broadcast_offset
        vw, vh = self.broadcast_size
        view[top:top+vh, left:left+vw] = cv2.resize(image, (vw, vh), interpolation=cv2.INTER_AREA)
        for track in frame.tracks:
            if track.footpoint is None:
                continue
            px = round(track.footpoint[0]*self.source_scale[0])+left
            py = round(track.footpoint[1]*self.source_scale[1])+top
            if not (left <= px < left+vw and top <= py < top+vh):
                continue
            axes = (7, 3) if track is frame.controller else (5, 2)
            cv2.ellipse(view, (px, py), axes, 0, 0, 360, INK, 3, cv2.LINE_AA)
            cv2.ellipse(view, (px, py), axes, 0, 0, 360,
                        GOLD if track is frame.controller else track.color, 1, cv2.LINE_AA)

    def render(self, image, frame, index, total, timestamp):
        output = self.background.copy()
        scene = self.stage_background.copy()
        progress = index / max(1, total-1)
        camera, elevation = camera_at(progress)
        self.draw_court(scene, camera, frame.camera_view)
        self.update_trails(frame)
        self.draw_trails(scene, camera, frame)
        elements = [(camera.depth(floor_point(track.scene_xy)), track) for track in frame.tracks]
        elements.extend((camera.depth((x, 7.5, 1.5)), sign)
                        for x, sign in ((.6, 1), (27.4, -1)))
        for _, element in sorted(elements, key=lambda item: item[0], reverse=True):
            if isinstance(element, Track):
                self.draw_track(scene, camera, element, frame.controller, timestamp)
            else:
                draw_hoop(scene, camera, element)
        label(scene, 'TOP-DOWN' if elevation >= 89.9 else 'PERSPECTIVE',
              25, 22, 15, TEAM['A'], bold=True)
        if frame.camera_view is None:
            label(scene, 'Camera view unavailable', STAGE[2]-25, 22, 15, MUTED, align='right')
        elif frame.camera_view:
            label(scene, 'Estimated camera view', STAGE[2]-25, 22, 15, CAMERA_VIEW, align='right')
        else:
            label(scene, 'Court outside camera view', STAGE[2]-25, 22, 15, MUTED, align='right')
        if not frame.tracks:
            label(scene, 'No projected tracks', STAGE[2]//2, 554, 18, MUTED, align='center')
        x, y, width, height = STAGE
        output[y:y+height, x:x+width] = scene
        self.draw_broadcast(output, image, frame)
        label(output, str(len(frame.tracks)), 1555, 742, 28, bold=True, align='right')
        cv2.line(output, (44, 823), (1556, 823), LINE, 3, cv2.LINE_AA)
        playhead = 44+round(1512*progress)
        cv2.line(output, (44, 823), (playhead, 823), TEAM['A'], 3, cv2.LINE_AA)
        cv2.circle(output, (playhead, 823), 5, TEAM['A'], -1, cv2.LINE_AA)
        label(output, f'{timestamp:05.2f}s', 44, 847, 24, bold=True)
        label(output, 'SOURCE TIME', 142, 853, 14, MUTED, bold=True)
        return output
