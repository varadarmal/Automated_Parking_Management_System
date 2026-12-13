"""Run slot detection on a pair of images (empty reference + test image).

Example:
    python scripts/detect_image.py samples/lot_8slots_empty.jpg samples/lot_8slots_occupied.jpg --slots 8 --save out.jpg
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parking_detection import align_to_reference, check_slots, draw_results, evenly_split_slots, make_reference


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("empty", help="image of the empty lot (reference)")
    p.add_argument("test", help="image to check")
    p.add_argument("--slots", type=int, default=8, help="number of equal-width slots (default 8)")
    p.add_argument("--ratio", type=float, default=0.10, help="changed-pixel ratio for 'Occupied' (default 0.10)")
    p.add_argument("--no-align", action="store_true", help="skip camera-shift alignment")
    p.add_argument("--save", help="write the annotated result to this path")
    p.add_argument("--show", action="store_true", help="open a preview window")
    a = p.parse_args()

    empty, test = cv2.imread(a.empty), cv2.imread(a.test)
    if empty is None or test is None:
        sys.exit("Could not read one of the images - check the paths.")
    test = cv2.resize(test, (empty.shape[1], empty.shape[0]))

    if not a.no_align:
        test = align_to_reference(test, empty)

    slots = evenly_split_slots(empty.shape[1], empty.shape[0], a.slots)
    statuses = check_slots(test, make_reference(empty), slots, diff_ratio=a.ratio)
    for i, s in enumerate(statuses, 1):
        print(f"Slot {i}: {s}")

    result = draw_results(test, slots, statuses)
    if a.save:
        cv2.imwrite(a.save, result)
        print(f"Saved {a.save}")
    if a.show:
        cv2.imshow("Parking Slot Detection", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
