# Automated Parking Management System

Computer-vision prototype for an **Automated Parking Management System**, built as a B.Tech Robotics & AI project at Jawaharlal Nehru Engineering College. A fixed camera watches a model parking lot, and each slot is classified as **Empty** or **Occupied** in real time.

![Result](samples/result_8slots.jpg)

*Slot 5 is detected as occupied by the toy car; all other slots are empty.*

## How it works

1. Capture a reference image of the **empty** lot.
2. For every new frame, convert to grayscale and apply a Gaussian blur.
3. *(Optional)* Align the frame to the reference with ORB features + a RANSAC homography, which compensates for small camera shifts.
4. For each slot, compute the absolute difference against the reference and threshold it.
5. If the fraction of changed pixels in the slot exceeds a ratio threshold, the slot is **Occupied**.

## Project structure

```
parking_detection/   # reusable detection module
scripts/
  detect_image.py    # run on an (empty, test) image pair
  live_feed.py       # live webcam detection
samples/             # example lot images and a result
```

## Setup

```bash
git clone https://github.com/<your-username>/Automated_Parking_Management_System.git
cd Automated_Parking_Management_System
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**On images**

```bash
python scripts/detect_image.py samples/lot_8slots_empty.jpg samples/lot_8slots_occupied.jpg --slots 8 --save result.jpg
```

Options: `--ratio` (changed-pixel ratio, default 0.10), `--no-align`, `--show`.

**Live webcam**

```bash
python scripts/live_feed.py
```

Press `e` with the lot empty to capture the reference, `q` to quit. Edit the `SLOTS` list in `scripts/live_feed.py` to match your camera view.

## Limitations

- Reference-frame differencing is sensitive to lighting changes and camera movement; the alignment step only handles small shifts. The ratio threshold needs tuning per setup.
- Slots are fixed rectangles, not detected automatically.
- This is a detection prototype only; there is no reservation, database, or hardware (ESP32/IoT) integration yet.

## Possible next steps

- Learned detector (e.g. a small CNN or YOLO) for robustness to lighting
- Backend + dashboard to publish slot status
- ESP32/MQTT integration for physical indicators

## Author

Varad Armal
