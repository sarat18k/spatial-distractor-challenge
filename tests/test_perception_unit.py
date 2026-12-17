"""Indexing check for outline alignment. No browser."""
import numpy as np

from distractor_agent.perception import alignment_peaks, edge_band, hole_mask


def test_peak_lands_on_the_translated_rectangle():
    image = np.zeros((180, 180, 3), dtype=np.uint8)
    image[:] = (40, 50, 80)
    # Opaque hole: a 20x50 rectangle whose centroid is (100, 90).
    image[65:115, 90:110] = (5, 8, 12)
    hole = hole_mask(image, tray_y=180)
    edge = edge_band(hole)

    mask = np.zeros((180, 180), dtype=bool)
    mask[10:60, 5:25] = True  # same rectangle, centroid (15, 35)
    peaks = alignment_peaks(edge, mask, cx=15, cy=35, k=3)
    assert peaks, "expected at least one alignment peak"
    px, py, rate = peaks[0]
    assert abs(px - 100) <= 3
    assert abs(py - 90) <= 3
    assert rate > 0.4
