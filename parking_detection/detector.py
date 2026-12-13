"""Parking slot occupancy detection using background (reference-frame) differencing."""
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

EMPTY, OCCUPIED, NA = "Empty", "Occupied", "N/A"


@dataclass(frozen=True)
class Slot:
    x: int
    y: int
    w: int
    h: int


def evenly_split_slots(width: int, height: int, count: int) -> List[Slot]:
    """Split a frame into `count` equal-width vertical slots."""
    slot_w = width // count
    return [Slot(i * slot_w, 0, slot_w, height) for i in range(count)]


def _preprocess(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 3)


def make_reference(empty_frame: np.ndarray) -> np.ndarray:
    """Convert an image of the empty lot into the grayscale reference."""
    return _preprocess(empty_frame)


def align_to_reference(frame: np.ndarray, reference_bgr: np.ndarray) -> np.ndarray:
    """Warp `frame` onto `reference_bgr` using ORB features + a RANSAC homography.

    Compensates for small camera shifts between the reference and the current
    frame. Returns the frame unchanged if too few matches are found.
    """
    g1 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(4000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return frame
    matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda m: m.distance)[:300]
    if len(matches) < 12:
        return frame
    src = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        return frame
    return cv2.warpPerspective(frame, H, (reference_bgr.shape[1], reference_bgr.shape[0]))


def check_slots(
    frame: np.ndarray,
    reference: np.ndarray,
    slots: List[Slot],
    diff_ratio: float = 0.06,
    pixel_threshold: int = 30,
) -> List[str]:
    """Return one status per slot: Occupied / Empty / N/A.

    A slot is Occupied when the fraction of pixels that differ from the empty
    reference by more than `pixel_threshold` exceeds `diff_ratio`.
    """
    gray = _preprocess(frame)
    statuses = []
    for s in slots:
        ref_crop = reference[s.y:s.y + s.h, s.x:s.x + s.w]
        cur_crop = gray[s.y:s.y + s.h, s.x:s.x + s.w]
        if ref_crop.shape != cur_crop.shape or ref_crop.size == 0:
            statuses.append(NA)  # slot lies outside the frame
            continue
        diff = cv2.absdiff(ref_crop, cur_crop)
        _, mask = cv2.threshold(diff, pixel_threshold, 255, cv2.THRESH_BINARY)
        changed = np.count_nonzero(mask)
        statuses.append(OCCUPIED if changed > diff_ratio * s.w * s.h else EMPTY)
    return statuses


_COLORS = {OCCUPIED: (0, 0, 255), EMPTY: (0, 255, 0), NA: (128, 128, 128)}


def draw_results(frame: np.ndarray, slots: List[Slot], statuses: List[str]) -> np.ndarray:
    """Return a copy of `frame` with slot boxes and labels drawn on it."""
    out = frame.copy()
    for i, (s, status) in enumerate(zip(slots, statuses), start=1):
        color = _COLORS[status]
        cv2.rectangle(out, (s.x, s.y), (s.x + s.w, s.y + s.h), color, 2)
        cv2.putText(out, status, (s.x + 5, s.y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(out, f"Slot {i}", (s.x + 5, s.y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
    return out
