"""One puzzle episode: harness tools plus the geometry the model reasons over.

The model decides the next tool. This object only executes that decision, keeps
the silhouettes, and refuses to spend budget once the answer is determined.
"""
from __future__ import annotations

import io
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from harness.session import BudgetExceeded, ToolsProxy

from .perception import (
    PARK_XY,
    alignment_peaks,
    dilate,
    edge_band,
    hole_mask,
    mask_from_diff,
    segment_tray,
    stamp,
)

class Episode:
    def __init__(self, tools: ToolsProxy):
        self.tools = tools
        self.ready = False
        self.submitted = False
        self.submitted_ids: List[int] = []
        self.pieces: List[dict] = []
        self.masks: Dict[int, np.ndarray] = {}
        self.refs: Dict[int, Tuple[float, float]] = {}
        self.hole: Optional[np.ndarray] = None
        self.failed = set()  # (piece_id, x, y) already probed
        self.snapped: List[int] = []
        self.n_dist = 2
        self.n_real = 4
        self.refined = False
        self.tray_y = 560
        self.last_image: Optional[np.ndarray] = None
        self.image_png: Optional[bytes] = None
        self.refuse_submit = 0
        self.suggestion: Optional[dict] = None
        self.probe_count = 0
        self.misses = 0

    # ---- perception state -------------------------------------------------
    def _capture_moved(self, before: np.ndarray) -> np.ndarray:
        """Read the board after a move. The canvas repaints on the next frame,
        so a single read can still show the previous picture. Read again when
        the diff is empty.
        """
        png = self.tools.board_image_png()
        after = self._decode(png)
        if int(np.abs(before.astype(np.int16) - after.astype(np.int16)).sum()) < 1000:
            if self._calls_left() > 2:
                png = self.tools.board_image_png()
                after = self._decode(png)
        self.image_png = png
        return after

    def _decode(self, png: bytes) -> np.ndarray:
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))

    def _refresh(self) -> None:
        if self.hole is None or not self.hole.any():
            self.suggestion = None
            return
        edge = edge_band(self.hole)
        best = None
        for piece in self.pieces:
            pid = int(piece["id"])
            if pid in self.snapped:
                continue
            mask = self.masks.get(pid)
            if mask is None or int(mask.sum()) < 30:
                continue
            cx, cy = self.refs[pid]
            for px, py, rate in alignment_peaks(edge, mask, cx, cy, k=5):
                if (pid, int(px), int(py)) in self.failed:
                    continue
                if best is None or rate > best[0]:
                    best = (rate, pid, int(px), int(py))
                break
        if best is None:
            self.suggestion = None
        else:
            self.suggestion = {"rate": best[0], "id": best[1], "x": best[2], "y": best[3]}

    def _guess(self) -> List[int]:
        snapped = set(self.snapped)
        unsolved = [int(p["id"]) for p in self.pieces if int(p["id"]) not in snapped]
        if len(unsolved) > self.n_dist:
            unsolved.sort(key=lambda i: -sum(1 for f in self.failed if f[0] == i))
            unsolved = unsolved[: self.n_dist]
        if len(unsolved) < self.n_dist:
            for piece in self.pieces:
                pid = int(piece["id"])
                if pid not in unsolved and pid not in snapped:
                    unsolved.append(pid)
                if len(unsolved) >= self.n_dist:
                    break
        return unsolved[: self.n_dist]

    def _status(self) -> str:
        if self.suggestion:
            nxt = (
                f"probe piece {self.suggestion['id']} at "
                f"({self.suggestion['x']}, {self.suggestion['y']}) "
                f"alignment={self.suggestion['rate']:.2f}"
            )
        else:
            nxt = "no drop point left"
        return (
            f"Snapped {len(self.snapped)}/{self.n_real}: {sorted(self.snapped)}. "
            f"Calls {self.tools.calls_used}/{self.tools.budget}. "
            f"Next: {nxt}. "
            f"Distractor guess if you stopped now: {self._guess()}."
        )

    def _calls_left(self) -> int:
        return int(self.tools.budget) - int(self.tools.calls_used)

    def _subtract(self, pid: int, x: float, y: float) -> None:
        mask = self.masks.get(pid)
        if mask is None or self.hole is None:
            return
        cx, cy = self.refs[pid]
        placed = stamp(mask, cx, cy, x, y, self.hole.shape)
        self.hole = self.hole & ~dilate(placed, 1)

    # ---- tools ------------------------------------------------------------
    def geometry_report(self) -> str:
        if self.ready:
            return "Geometry is already loaded. Do not pay for it again. " + self._status()
        task = self.tools.task()
        self.n_dist = int(task.get("n_distractors", 2))
        n_pieces = int(task.get("n_pieces", 6))
        self.n_real = n_pieces - self.n_dist
        canvas = task.get("canvas") or {}
        tray = canvas.get("tray") or {}
        self.tray_y = int(tray.get("y", 560))
        self.pieces = self.tools.list_pieces()
        png = self.tools.board_image_png()
        self.image_png = png
        img = self._decode(png)
        self.last_image = img
        self.hole = hole_mask(img, self.tray_y)
        self.masks = segment_tray(img, self.pieces, self.tray_y)
        self.refs = {int(p["id"]): (float(p["x"]), float(p["y"])) for p in self.pieces}
        self.ready = True
        self._refresh()
        self.tools.remember("hypothesis", self._guess())
        lines = ["Geometry report. Alignment is the share of the outline on the hole edge."]
        if self.hole is None or not self.hole.any():
            lines.append("No hole silhouette was visible. Submit the distractor guess.")
        else:
            edge = edge_band(self.hole)
            for piece in self.pieces:
                pid = int(piece["id"])
                peaks = alignment_peaks(edge, self.masks[pid], *self.refs[pid], k=1)
                if peaks:
                    px, py, rate = peaks[0]
                    lines.append(f"  piece {pid}: best drop ({px}, {py}) alignment={rate:.2f}")
                else:
                    lines.append(f"  piece {pid}: no outline")
        lines.append(self._status())
        lines.append(
            "Probe the next suggestion. If a probe does not snap, call "
            "refine_silhouettes once before probing again. Submit as soon as "
            "4 pieces have snapped."
        )
        return "\n".join(lines)

    def probe(self, piece_id: int, x: float, y: float) -> str:
        if self.submitted:
            return f"Already submitted {self.submitted_ids}."
        if not self.ready:
            return "Call geometry_report first."
        if len(self.snapped) >= self.n_real:
            return self.submit(self._guess())
        if self._calls_left() <= 1:
            return self.submit(self._guess())
        piece_id = int(piece_id)
        x, y = float(x), float(y)
        key = (piece_id, int(round(x)), int(round(y)))
        if piece_id in self.snapped or key in self.failed:
            self._refresh()
            return "That drop was already resolved. " + self._status()
        if self.probe_count >= 12:
            return self.submit(self._guess())
        try:
            result = self.tools.try_fit(piece_id, x, y)
        except BudgetExceeded:
            return self.submit(self._guess())
        self.probe_count += 1
        self.last_image = None  # the board changed; a later refine must re-capture
        snapped = bool(result.get("snapped"))
        self.tools.remember(
            f"probe_{self.probe_count}",
            {"id": piece_id, "x": key[1], "y": key[2], "snapped": snapped},
        )
        if snapped:
            self.snapped.append(piece_id)
            self._subtract(piece_id, x, y)
        else:
            self.failed.add(key)
            self.misses += 1
        self._refresh()
        self.tools.remember("hypothesis", self._guess())
        if len(self.snapped) >= self.n_real:
            return (
                f"Piece {piece_id} snapped. Four real pieces are confirmed. "
                f"Submit {self._guess()} now. " + self._status()
            )
        word = "snapped" if snapped else "did not snap"
        return f"Piece {piece_id} at ({key[1]}, {key[2]}) {word}. " + self._status()

    def refine_silhouettes(self) -> str:
        if self.submitted:
            return f"Already submitted {self.submitted_ids}."
        if not self.ready:
            return "Call geometry_report first."
        if self.refined:
            return "Silhouettes were already re-measured. " + self._status()
        if self._calls_left() < 6:
            self.refined = True
            return "Not enough budget to re-measure. Probe the current suggestion. " + self._status()
        # Positions may have changed if a previous probe missed.
        if self.failed:
            current = {int(p["id"]): p for p in self.tools.list_pieces()}
            for pid, piece in current.items():
                if pid not in self.snapped:
                    self.refs[pid] = (float(piece["x"]), float(piece["y"]))
        for piece in self.pieces:
            pid = int(piece["id"])
            if pid in self.snapped:
                continue
            if self._calls_left() < 4:
                break
            if self.last_image is None:
                try:
                    before_png = self.tools.board_image_png()
                except BudgetExceeded:
                    break
                before = self._decode(before_png)
            else:
                before = self.last_image
            cx, cy = self.refs[pid]
            try:
                parked = self.tools.try_fit(pid, PARK_XY[0], PARK_XY[1])
                after = self._capture_moved(before)
            except BudgetExceeded:
                break
            self.last_image = after
            if parked.get("snapped"):
                # The corner was this piece's home. Treat the snap as proof.
                self.snapped.append(pid)
                self._subtract(pid, PARK_XY[0], PARK_XY[1])
                continue
            measured = mask_from_diff(before, after, cx, cy)
            if int(measured.sum()) >= 30:
                self.masks[pid] = measured
                self.refs[pid] = (cx, cy)
        self.refined = True
        self.failed.clear()  # new silhouettes; old misses were about the old outlines
        self._refresh()
        self.tools.remember("refined", True)
        self.tools.remember("hypothesis", self._guess())
        return "Re-measured the unsolved silhouettes. " + self._status()

    def submit(self, ids: List[int]) -> str:
        if self.submitted:
            return f"Already submitted {self.submitted_ids}."
        try:
            cleaned = [int(i) for i in list(ids)]
        except (TypeError, ValueError):
            cleaned = []
        determined = len(self.snapped) >= self.n_real
        if determined or (self.snapped and self._calls_left() <= 3):
            cleaned = self._guess()
        if len(cleaned) != self.n_dist and not determined and self.refuse_submit < 1 and self._calls_left() > 4:
            self.refuse_submit += 1
            return (
                f"Submit exactly {self.n_dist} ids. "
                f"Current best is {self._guess()}. " + self._status()
            )
        if len(cleaned) != self.n_dist:
            cleaned = self._guess()
        # Snaps are ground truth: never name a snapped piece as a distractor.
        cleaned = [i for i in cleaned if i not in self.snapped]
        if len(cleaned) != self.n_dist:
            cleaned = self._guess()
        self.tools.remember("submitted", cleaned)
        self.tools.submit_distractors(cleaned)
        self.submitted_ids = list(cleaned)
        self.submitted = True
        return f"Submitted {cleaned}."

    # ---- scripted controller (same policy as the prompt) ------------------
    def scripted_action(self) -> Tuple[str, dict]:
        if self.submitted:
            return "submit_distractors", {"ids": self.submitted_ids}
        if not self.ready:
            return "geometry_report", {}
        if len(self.snapped) >= self.n_real or self._calls_left() <= 2 or self.suggestion is None:
            return "submit_distractors", {"ids": self._guess()}
        # A miss means the tray crop clipped the outline. Re-measure once, then
        # probe again. A lower score that has not missed yet is still worth a drop:
        # on a normal cut it is the true home.
        if self.misses >= 1 and not self.refined and self._calls_left() > 12:
            return "refine_silhouettes", {}
        return "probe", {
            "piece_id": self.suggestion["id"],
            "x": self.suggestion["x"],
            "y": self.suggestion["y"],
        }
