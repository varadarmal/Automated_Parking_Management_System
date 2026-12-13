"""Live webcam slot detection.

Keys: 'e' = capture the empty-lot reference frame, 'q' = quit.
Edit SLOTS below to match your camera view.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parking_detection import Slot, check_slots, draw_results, make_reference

WIDTH, HEIGHT = 1280, 720
SLOTS = [Slot(20 + i * 130, 50, 120, 300) for i in range(8)]  # adjust to your camera


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--ratio", type=float, default=0.02, help="changed-pixel ratio for 'Occupied'")
    a = p.parse_args()

    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        sys.exit("Could not open camera.")
    print("Press 'e' to capture the empty reference frame, 'q' to quit.")

    reference = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (WIDTH, HEIGHT))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("e"):
            reference = make_reference(frame)
            print("Empty reference captured.")
        if reference is not None:
            statuses = check_slots(frame, reference, SLOTS, diff_ratio=a.ratio)
            frame = draw_results(frame, SLOTS, statuses)
        cv2.imshow("Parking Slot Detection", frame)
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
