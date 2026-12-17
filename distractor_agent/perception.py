"""Shape perception from board pixels.

The hole is an opaque near-black fill. Real fragments tile it and, under
translation only, their outlines land on the hole silhouette. Distractors come
from a different cut and do not. This module turns a board PNG plus piece
centroids into a hole mask and one silhouette per piece. It does not know
which ids are distractors.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

# Tray background painted by the game (`#11151c`). Piece texture sits on top of it.
TRAY_COLOR = np.array([17, 21, 28], dtype=np.int16)
# Park-and-diff ignores this corner; it is outside every hole the game generates.
PARK_XY = (30.0, 30.0)


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(radius):
        prev = out.copy()
        out[1:] |= prev[:-1]
        out[:-1] |= prev[1:]
        out[:, 1:] |= prev[:, :-1]
        out[:, :-1] |= prev[:, 1:]
    return out


def erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return ~dilate(~mask, radius)


def hole_mask(img: np.ndarray, tray_y: int) -> np.ndarray:
    """Largest near-black component on the board. That is the opaque hole."""
    dark = (img[:, :, 0] <= 14) & (img[:, :, 1] <= 18) & (img[:, :, 2] <= 22)
    if tray_y < dark.shape[0]:
        dark[int(tray_y):] = False
    labeled, n = ndimage.label(dark)
    if n == 0:
        return np.zeros(dark.shape, dtype=bool)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == int(counts.argmax())


def edge_band(hole: np.ndarray) -> np.ndarray:
    """A 2px band just inside the silhouette. Piece outlines are matched to it."""
    core = erode(dilate(hole, 1), 1)
    return core & ~erode(core, 2)


def segment_tray(img: np.ndarray, pieces: list, tray_y: int) -> dict:
    """Silhouette of each piece from the pixels that are not tray-colored.

    Pieces that overlap in the tray are split by nearest centroid. The mask is
    eroded by 2px so the stroke, which hangs just outside the true polygon,
    does not count against the hole.
    """
    height, width = img.shape[:2]
    dist = np.linalg.norm(img.astype(np.int16) - TRAY_COLOR, axis=2)
    foreground = dist > 30
    if tray_y < height:
        foreground[: int(tray_y)] = False
    foreground = ndimage.binary_closing(foreground, iterations=1)
    labeled, _ = ndimage.label(foreground)

    centroids = {
        int(p["id"]): (int(round(p["x"])), int(round(p["y"]))) for p in pieces
    }
    component_of = {}
    for pid, (cx, cy) in centroids.items():
        found = 0
        for rad in range(0, 15):
            y0, y1 = max(0, cy - rad), min(height, cy + rad + 1)
            x0, x1 = max(0, cx - rad), min(width, cx + rad + 1)
            window = labeled[y0:y1, x0:x1]
            vals = window[window > 0]
            if len(vals):
                found = int(np.bincount(vals).argmax())
                break
        component_of[pid] = found

    groups: dict = {}
    for pid, comp in component_of.items():
        groups.setdefault(comp, []).append(pid)

    masks = {pid: np.zeros((height, width), dtype=bool) for pid in centroids}
    for comp, members in groups.items():
        if comp == 0:
            continue
        region = labeled == comp
        if len(members) == 1:
            masks[members[0]] = region
            continue
        ys, xs = np.nonzero(region)
        points = np.stack([xs, ys], axis=1).astype(np.float32)
        centers = np.array([centroids[m] for m in members], np.float32)
        owner = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(1)
        for index, pid in enumerate(members):
            chosen = owner == index
            masks[pid][ys[chosen], xs[chosen]] = True

    for pid in list(masks):
        mask = masks[pid]
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            continue
        y0, y1 = max(0, int(ys.min()) - 2), min(height, int(ys.max()) + 3)
        x0, x1 = max(0, int(xs.min()) - 2), min(width, int(xs.max()) + 3)
        crop = mask[y0:y1, x0:x1]
        filled = ndimage.binary_fill_holes(crop)
        updated = mask.copy()
        updated[y0:y1, x0:x1] = filled
        # Do not invent pixels on the board. Only the tray portion was measured.
        updated[: int(tray_y)] = mask[: int(tray_y)]
        masks[pid] = erode(updated, 2)
    return masks


def alignment_peaks(edge: np.ndarray, mask: np.ndarray, cx: float, cy: float,
                    k: int = 5, min_dist: int = 16) -> list:
    """Top translations of `mask` whose boundary lands on the hole edge.

    Returns (x, y, rate) for the piece centroid, best first. `rate` is the
    fraction of boundary pixels that hit the edge band.
    """
    boundary = mask & ~erode(mask, 1)
    ys, xs = np.nonzero(boundary)
    if len(ys) < 15:
        return []
    dx = xs.astype(np.int32) - int(round(cx))
    dy = ys.astype(np.int32) - int(round(cy))
    x0, y0 = int(dx.min()), int(dy.min())
    kernel = np.zeros((int(dy.max()) - y0 + 1, int(dx.max()) - x0 + 1), np.float32)
    kernel[dy - y0, dx - x0] = 1
    corr = fftconvolve(edge.astype(np.float32), kernel[::-1, ::-1], mode="full")
    height, width = kernel.shape
    work = corr.copy()
    total = float(kernel.sum()) or 1.0
    found = []
    for _ in range(k):
        iy, ix = np.unravel_index(int(work.argmax()), work.shape)
        value = float(work[iy, ix])
        if value <= 1:
            break
        px = (ix - (width - 1)) - x0
        py = (iy - (height - 1)) - y0
        found.append((int(px), int(py), value / total))
        y_lo, y_hi = max(0, iy - min_dist), min(work.shape[0], iy + min_dist + 1)
        x_lo, x_hi = max(0, ix - min_dist), min(work.shape[1], ix + min_dist + 1)
        work[y_lo:y_hi, x_lo:x_hi] = 0
    return found


def stamp(mask: np.ndarray, cx: float, cy: float, px: float, py: float, shape) -> np.ndarray:
    """Translate a silhouette so its reference centroid moves from (cx, cy) to (px, py)."""
    out = np.zeros(shape, dtype=bool)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return out
    nx = xs + int(round(px)) - int(round(cx))
    ny = ys + int(round(py)) - int(round(cy))
    height, width = shape
    ok = (nx >= 0) & (ny >= 0) & (nx < width) & (ny < height)
    out[ny[ok], nx[ok]] = True
    return out


def mask_from_diff(before: np.ndarray, after: np.ndarray, cx: float, cy: float,
                   park=PARK_XY) -> np.ndarray:
    """Silhouette of a piece that was just moved to `park`.

    The difference image contains the old footprint and the parked footprint.
    The parked corner is discarded; the component nearest the old centroid is
    the piece, including any part that overhangs the board.
    """
    delta = np.abs(before.astype(np.int16) - after.astype(np.int16)).sum(axis=2) > 40
    height, width = delta.shape
    yy, xx = np.ogrid[:height, :width]
    park_zone = (xx - park[0]) ** 2 + (yy - park[1]) ** 2 < 200 ** 2
    old = delta & ~park_zone
    labeled, n = ndimage.label(old)
    if n == 0:
        return np.zeros_like(old)
    cx_i = min(max(int(round(cx)), 0), width - 1)
    cy_i = min(max(int(round(cy)), 0), height - 1)
    comp = int(labeled[cy_i, cx_i])
    if comp == 0:
        best, best_d = 1, 1e18
        for c in range(1, n + 1):
            ys, xs = np.nonzero(labeled == c)
            d = (xs.mean() - cx) ** 2 + (ys.mean() - cy) ** 2
            if d < best_d:
                best, best_d = c, d
        comp = best
    mask = labeled == comp
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_erosion(mask, iterations=1)
    return mask
