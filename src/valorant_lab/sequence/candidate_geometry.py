"""Offline rendered-head supervision. Never import this module in inference.

Only verified train frames may call this helper. It projects diagnostic points
into the original RGB coordinates; it cannot declare a hidden head shootable.
Head LOS is a geometric visibility proxy, not pixel segmentation.
"""
import math


def visible_head_points(view, height, width):
    viewport = view["viewport"]
    if len(viewport) != 2 or any(not math.isfinite(x) or x <= 0 for x in viewport):
        raise ValueError("Finite positive viewport required")
    if height < 1 or width < 1:
        raise ValueError("Positive image dimensions required")
    points = []
    for target in view["targets"]:
        if not target.get("exists") or target.get("dead"):
            continue
        required = ("head_pixel", "behind_camera", "head_in_viewport", "head_line_of_sight")
        if any(k not in target for k in required):
            raise ValueError("Incomplete rendered visibility diagnostic")
        pixel = target["head_pixel"]
        if len(pixel) != 2 or any(not math.isfinite(x) for x in pixel):
            raise ValueError("Nonfinite head projection")
        if target["behind_camera"] or not target["head_in_viewport"] or not target["head_line_of_sight"]:
            continue
        x, y = pixel[0] * width / viewport[0], pixel[1] * height / viewport[1]
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Viewport flag and projection disagree")
        points.append((x, y))
    return points


def label_visible_candidate(view, target, height, width, *, split, expert, verified):
    if split != "train" or not expert or not verified:
        raise ValueError("Verified expert train RGB only; context/dev/validation/test cannot learn")
    points = visible_head_points(view, height, width)
    b = target.box
    # Two pixels cover subpixel rasterization around a head centre. This fixed
    # tolerance is a label association rule, not a gameplay success relaxation.
    matched = [p for p in points if b[0] - 2 <= p[0] <= b[2] + 2 and b[1] - 2 <= p[1] <= b[3] + 2]
    if not matched:
        return dict(label=0, reason="off_head" if points else "no_visible_head", target_aim=None)
    point = min(matched, key=lambda p: math.dist(p, target.aim))
    return dict(label=1, reason="visible_head", target_aim=list(point))
