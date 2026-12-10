"""Image-only, unlearned combat comparator for the red simulator mannequin.

This is NOT a learned policy, demonstration generator, general enemy detector,
navigation agent or replacement for the retained model. No world state is an
input. Missing detections never assert a kill. The default policy is untouched.
"""
from dataclasses import dataclass
import math
import numpy as np
from PIL import Image, ImageFilter
from .contract import NOOP, TURN_BINS


@dataclass(frozen=True)
class VisibleTarget:
    box: tuple[int, int, int, int]
    aim: tuple[float, float]
    red_pixels: int


def red_image_components(rgb, *, backend='python', connectivity='dilated4'):
    """Image-only proposals without assuming the whole torso is visible.

    Color threshold and connected-pixel minimum remain exactly the legacy ones.
    Semantic acceptance belongs to a learned detector, not this proposal stage.
    """
    if backend not in ('python','scipy'):
        raise ValueError('Explicit component execution backend required')
    if connectivity not in ('dilated4','raw8'):
        raise ValueError('Explicit connected-region protocol required')
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected uint8 HWC RGB')
    h, w = rgb.shape[:2]
    if min(h, w) < 16 or max(h, w) > 1024:
        raise ValueError('Bounded policy RGB dimensions required')
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    red = (r > 90) & (r > 1.6 * g) & (r > 1.5 * b)
    cutoff = int(h * .85)
    red[cutoff:] = False  # HUD/foreground exclusion, not target truth.
    connected = (np.asarray(Image.fromarray(red.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))) > 0
                 if connectivity=='dilated4' else red)
    neighbours=((-1,0),(1,0),(0,-1),(0,1))
    if connectivity=='raw8':neighbours+=((-1,-1),(-1,1),(1,-1),(1,1))
    if backend=='scipy':
        # Same four-neighbour connectivity, PIL dilation and row-major component
        # order as the reference DFS. Only the connected-region traversal moves
        # to compiled code. Import stays optional for Windows recording.
        from scipy.ndimage import label
        structure=(np.array([[0,1,0],[1,1,1],[0,1,0]],np.uint8)
                   if connectivity=='dilated4' else np.ones((3,3),np.uint8))
        labels,count=label(connected,structure=structure)
        detections=[]
        for number in range(1,count+1):
            ys,xs=np.where(red & (labels==number))
            if len(xs)<3:continue
            left,top,right,bottom=int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())
            height=bottom-top+1;upper=xs[ys<=top+max(1,height*.25)]
            detections.append(VisibleTarget((left,top,right,bottom),
                (float(upper.mean()),float(top+.12*(height-1))),len(xs)))
        return detections
    visited = np.zeros_like(connected); detections = []
    for y, x in zip(*np.where(connected)):
        if visited[y, x]:
            continue
        stack = [(int(y), int(x))]; visited[y, x] = True; points = []
        while stack:
            yy, xx = stack.pop()
            if red[yy, xx]:
                points.append((yy, xx))
            for dy, dx in neighbours:
                ny, nx = yy + dy, xx + dx
                if 0 <= ny < h and 0 <= nx < w and connected[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True; stack.append((ny, nx))
        if len(points) < 3:
            continue
        ys, xs = np.asarray(points).T
        left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        width, height = right - left + 1, bottom - top + 1
        upper = xs[ys <= top + max(1, height * .25)]
        aim = (float(upper.mean()), float(top + .12 * (height - 1)))
        detections.append(VisibleTarget((left, top, right, bottom), aim, len(points)))
    return detections


def visible_proposals(rgb, *, mode='all_components', backend='python'):
    """Versioned image regions; multiscale adds small unmerged raw components.

    The old order/64-region cap is unchanged. Identical boxes are deduplicated
    before the new mode's cap, avoiding contradictory duplicate supervision.
    A new head must explicitly declare this proposal mode before inference.
    """
    if mode not in ('all_components','multiscale_components_v1'):
        raise ValueError('Unknown proposal mode')
    regions=red_image_components(rgb,backend=backend)
    if mode=='multiscale_components_v1':
        known={d.box for d in regions}
        for d in red_image_components(rgb,backend=backend,connectivity='raw8'):
            if d.box not in known:
                regions.append(d);known.add(d.box)
    return sorted(regions,key=lambda d:d.red_pixels,reverse=True)[:64]


def detect_red_mannequin(rgb, *, reject_roi_boundary=False):
    """Preserved v1 whole-body heuristic; old models/receipts keep its meaning."""
    candidates=red_image_components(rgb);h,w=rgb.shape[:2];cutoff=int(h*.85)
    detections=[]
    for target in candidates:
        left,top,right,bottom=target.box;width=right-left+1;height=bottom-top+1
        if reject_roi_boundary and bottom>=cutoff-1:continue
        if height<5 or height<1.3*width or width>w/4 or height>h*.8:continue
        detections.append(target)
    if not detections:
        return None
    return min(detections, key=lambda d: (d.aim[0] - w / 2) ** 2 + (d.aim[1] - h / 2) ** 2)


class VisualCombatProbe:
    """20Hz image feedback with bounded 9-bin turn and single-tick fire pulses."""
    def __init__(self, horizontal_fov=103., *, reject_roi_boundary=False, shot_interval_frames=5, response='legacy'):
        if not math.isfinite(horizontal_fov) or not 1 < horizontal_fov < 179:
            raise ValueError('Invalid public camera FOV')
        self.horizontal_fov = float(horizontal_fov)
        if type(reject_roi_boundary) is not bool or type(shot_interval_frames) is not int or not 1 <= shot_interval_frames <= 20:
            raise ValueError('Explicit bounded image-feedback controls required')
        self.reject_roi_boundary = reject_roi_boundary
        self.shot_interval_frames = shot_interval_frames
        if response not in ('legacy','delayed-damped-v1'):
            raise ValueError('Explicit registered visual response required')
        self.response=response
        self.reset()

    def reset(self):
        self._stable = 0
        self._cooldown = 0
        self._steps = 0
        self.last = None

    def act(self, rgb):
        target = detect_red_mannequin(rgb, reject_roi_boundary=self.reject_roi_boundary)
        return self.act_from_visible_target(rgb, target)

    def act_from_visible_target(self, rgb, target, *, queued_look=(0., 0.), fire_evidence=True):
        """Execute an image detector's result; None must not fall back to color."""
        if target is not None and not isinstance(target, VisibleTarget):
            raise TypeError('Expected a visible image proposal or None')
        if type(fire_evidence) is not bool:raise ValueError('Explicit current fire evidence required')
        if (len(queued_look) != 2 or not all(math.isfinite(v) for v in queued_look)
                or any(abs(v) > max(abs(x) for x in TURN_BINS) for v in queued_look)):
            raise ValueError('Bounded own-command turn estimate required')
        if self.response=='delayed-damped-v1' and tuple(queued_look)!=(0.,0.):
            raise ValueError('Do not combine delay damping and queued-turn compensation')
        action = list(NOOP)
        self._cooldown = max(0, self._cooldown - 1)
        self._steps += 1
        self.last = dict(visible_target=target is not None, kill_inferred=False)
        if target is None:
            self._stable = 0
            self.last['decision_reason'] = 'no_current_visible_target'
            return action
        h, w = rgb.shape[:2]
        fx = (w / 2) / math.tan(math.radians(self.horizontal_fov) / 2)
        dx, dy = target.aim[0] - w / 2, target.aim[1] - h / 2
        yaw = math.degrees(math.atan2(dx, fx))
        pitch = -math.degrees(math.atan2(dy, math.hypot(fx, dx)))
        # Small-angle prediction for our accepted one-window-ahead input.
        # Not target tracking or a guarantee that the command will execute.
        remaining_yaw = yaw - queued_look[0]
        remaining_pitch = pitch - queued_look[1]
        tolerance = max(.45, min(1.2, (target.box[2] - target.box[0] + 1) * .18))
        # A one-window linearized feedback system has e[t+1]=e[t]-K*e[t-1].
        # K=.25 has repeated root .5; this motivates a single experiment, not
        # a guarantee under quantization, moving targets or imperfect vision.
        gain=.7 if self.response=='legacy' else .25
        for head, angle, pixel_error in ((3, remaining_yaw, dx), (4, remaining_pitch, dy)):
            action[head] = int(np.argmin(np.abs(np.asarray(TURN_BINS) - gain * angle)))
            if self.response=='delayed-damped-v1':
                if abs(pixel_error)<=tolerance:action[head]=4
                elif action[head]==4:action[head]=5 if angle>0 else 3
        current_aligned = abs(dx) <= tolerance and abs(dy) <= tolerance
        # Never fire merely because an estimated future turn might align us.
        # With no queued turn this is exactly the original image-only criterion.
        future_aligned = (tuple(queued_look) == (0., 0.) or
                          (abs(remaining_yaw) <= math.degrees(math.atan2(tolerance, fx)) and
                           abs(remaining_pitch) <= math.degrees(math.atan2(tolerance, math.hypot(fx, dx)))))
        aligned = current_aligned and future_aligned
        self._stable = self._stable + 1 if aligned else 0
        if aligned:
            action[3:5] = [4, 4]
        # At least 0.30 seconds without movement before first shot. No backend
        # grounded/speed/hp/visibility/kill flag is read by this comparator.
        ready = fire_evidence and self._stable >= 2 and self._steps >= 6 and self._cooldown == 0
        reason = ('no_current_fire_evidence' if not fire_evidence else 'fire' if ready else 'not_aligned' if not aligned else
                  'alignment_unstable' if self._stable < 2 else
                  'settling_before_shot' if self._steps < 6 else 'shot_cooldown')
        cooldown_before_decision = self._cooldown
        if ready:
            action[6] = 1
            self._cooldown = self.shot_interval_frames
        self.last.update(box=list(target.box), aim=list(target.aim), error_pixels=[dx, dy],
                         aligned=aligned, stable_frames=self._stable,
                         current_aligned=current_aligned, queued_look=list(queued_look),
                         decision_reason=reason,eligible_on_observation=ready,
                         observed_control_frames=self._steps,cooldown_before_decision=cooldown_before_decision,
                         predicted_error_degrees=[remaining_yaw, remaining_pitch],
                         queued_look_is_estimate=True)
        if self.response!='legacy':self.last['response']=self.response
        return action
