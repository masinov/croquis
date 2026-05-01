"""Small numeric helpers used by the pencil backend."""

from __future__ import annotations

import math
from collections import deque
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

try:
    from scipy import ndimage

    SCIPY_AVAILABLE = True
except Exception:
    ndimage = None
    SCIPY_AVAILABLE = False


def gaussian(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return a.astype(np.float32)
    if SCIPY_AVAILABLE:
        return ndimage.gaussian_filter(a, sigma=sigma).astype(np.float32)
    img = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), mode="L")
    return (
        np.asarray(img.filter(ImageFilter.GaussianBlur(radius=sigma))).astype(np.float32)
        / 255.0
    ).astype(np.float32)


def gradient(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if SCIPY_AVAILABLE:
        return (
            ndimage.sobel(a, axis=1).astype(np.float32),
            ndimage.sobel(a, axis=0).astype(np.float32),
        )
    p = np.pad(a, 1, mode="edge")
    gx = (
        -p[:-2, :-2]
        - 2 * p[1:-1, :-2]
        - p[2:, :-2]
        + p[:-2, 2:]
        + 2 * p[1:-1, 2:]
        + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2]
        - 2 * p[:-2, 1:-1]
        - p[:-2, 2:]
        + p[2:, :-2]
        + 2 * p[2:, 1:-1]
        + p[2:, 2:]
    )
    return gx.astype(np.float32), gy.astype(np.float32)


def distance_transform(active: np.ndarray) -> np.ndarray:
    if SCIPY_AVAILABLE:
        return ndimage.distance_transform_edt(active).astype(np.float32)
    work = active.astype(bool).copy()
    dist = np.zeros(active.shape, dtype=np.float32)
    depth = 0.0
    while np.any(work):
        depth += 1.0
        eroded = binary_erode(work, 1)
        boundary = work & ~eroded
        dist[boundary] = depth
        work = eroded
    return dist


def binary_erode(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = mask.astype(bool)
    for _ in range(max(0, iterations)):
        if SCIPY_AVAILABLE:
            out = ndimage.binary_erosion(out, structure=np.ones((3, 3), dtype=bool))
            continue
        e = np.zeros_like(out)
        if out.shape[0] > 2 and out.shape[1] > 2:
            core = out[1:-1, 1:-1]
            e[1:-1, 1:-1] = (
                core
                & out[:-2, 1:-1]
                & out[2:, 1:-1]
                & out[1:-1, :-2]
                & out[1:-1, 2:]
                & out[:-2, :-2]
                & out[:-2, 2:]
                & out[2:, :-2]
                & out[2:, 2:]
            )
        out = e
    return out


def label_connected_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    if SCIPY_AVAILABLE:
        labels, n = ndimage.label(mask.astype(bool), structure=np.ones((3, 3), dtype=bool))
        return labels.astype(np.int32), int(n)
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or labels[y, x] != 0:
                continue
            current += 1
            q = deque([(y, x)])
            labels[y, x] = current
            while q:
                cy, cx = q.popleft()
                for ny in range(max(0, cy - 1), min(h, cy + 2)):
                    for nx in range(max(0, cx - 1), min(w, cx + 2)):
                        if mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = current
                            q.append((ny, nx))
    return labels, current


def remove_small_objects(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1:
        return mask.astype(bool)
    labels, n = label_connected_components(mask)
    out = np.zeros_like(mask, dtype=bool)
    for label_id in range(1, n + 1):
        comp = labels == label_id
        if int(comp.sum()) >= min_area:
            out |= comp
    return out


def connected_from_seed(candidate: np.ndarray, seed_x: int, seed_y: int, max_area: int) -> np.ndarray:
    h, w = candidate.shape
    out = np.zeros((h, w), dtype=bool)
    if not (0 <= seed_x < w and 0 <= seed_y < h) or not candidate[seed_y, seed_x]:
        return out
    stack = [(seed_y, seed_x)]
    out[seed_y, seed_x] = True
    area = 0
    while stack:
        y, x = stack.pop()
        area += 1
        if area >= max_area:
            break
        for ny in range(max(0, y - 1), min(h, y + 2)):
            for nx in range(max(0, x - 1), min(w, x + 2)):
                if candidate[ny, nx] and not out[ny, nx]:
                    out[ny, nx] = True
                    stack.append((ny, nx))
    return out


def sample_scalar(a: np.ndarray, x: float, y: float) -> float:
    h, w = a.shape
    if x < 0 or y < 0 or x > w - 1 or y > h - 1:
        return 0.0
    x0 = int(math.floor(x))
    x1 = min(w - 1, x0 + 1)
    y0 = int(math.floor(y))
    y1 = min(h - 1, y0 + 1)
    tx = x - x0
    ty = y - y0
    v00 = float(a[y0, x0])
    v10 = float(a[y0, x1])
    v01 = float(a[y1, x0])
    v11 = float(a[y1, x1])
    return (1 - tx) * (1 - ty) * v00 + tx * (1 - ty) * v10 + (1 - tx) * ty * v01 + tx * ty * v11


def sample_angle(cos2_field: np.ndarray, sin2_field: np.ndarray, x: float, y: float) -> float:
    c = sample_scalar(cos2_field, x, y)
    s = sample_scalar(sin2_field, x, y)
    return 0.5 * math.atan2(s, c)


def in_bounds(a: np.ndarray, x: float, y: float) -> bool:
    h, w = a.shape
    return 0.0 <= x < w - 1 and 0.0 <= y < h - 1


def polyline_length(points: Sequence[Tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    return float(
        sum(math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]))
    )


def simplify_polyline_spacing(points: Sequence[Tuple[float, float]], spacing: float) -> List[Tuple[float, float]]:
    if len(points) <= 2:
        return list(points)
    out = [points[0]]
    last = points[0]
    accum = 0.0
    for p in points[1:-1]:
        d = math.hypot(p[0] - last[0], p[1] - last[1])
        accum += d
        if accum >= spacing:
            out.append(p)
            last = p
            accum = 0.0
    out.append(points[-1])
    return out


def blend_unoriented_angle(a: float, b: float, wa: float) -> float:
    wa = float(np.clip(wa, 0.0, 1.0))
    za = complex(math.cos(2.0 * a), math.sin(2.0 * a))
    zb = complex(math.cos(2.0 * b), math.sin(2.0 * b))
    z = wa * za + (1.0 - wa) * zb
    if abs(z) < 1e-8:
        return a
    return 0.5 * math.atan2(z.imag, z.real)


def lerp(a: float, b: float, t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return a * (1.0 - t) + b * t
