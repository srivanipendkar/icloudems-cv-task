"""
Smart Campus - Real-time CV pipeline
iCloudEMS Computer Vision Engineer - Live Task

Detects: entry/exit, motion, running attendance, unique entries,
seated vs standing/moving, frame blur/quality, room occupancy,
and a bonus "lights on but empty" flag.

Run:
    python main.py --source 0                 # webcam
    python main.py --source path/to/video.mp4 # video file, streamed frame-by-frame
    python main.py --source 0 --line 0.6       # move the entry/exit line (fraction of height)
"""

import argparse
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------- CONFIG ----------------
SAMPLE_FPS = 8                 # target processing rate (sampling, not every frame)
BLUR_THRESHOLD = 100.0         # laplacian variance below this = blurry
MOTION_DIFF_THRESHOLD = 25     # pixel intensity diff to count as "changed"
MOTION_MIN_AREA = 2000         # min contour area (px) to call it real motion, not noise
SEATED_ASPECT_RATIO = 1.2      # bbox height/width below this => treat as seated
ACTIVITY_SMALL_RATIO = 0.02    # fraction of a person's box that must change -> "small movement"
ACTIVITY_LARGE_RATIO = 0.12    # fraction of a person's box that must change -> "moving"
EXIT_GRACE_FRAMES = 30         # processed frames a track can vanish for before we drop it
LIGHTS_ON_BRIGHTNESS = 90      # mean grayscale brightness above this => lights likely on
# -----------------------------------------


class PersonTrack:
    def __init__(self, track_id, centroid, side, frame_idx):
        self.id = track_id
        self.positions = deque(maxlen=5)
        self.positions.append(centroid)
        self.side = side              # "in" or "out" relative to the line
        self.last_seen_frame = frame_idx
        self.status = "unknown"       # "Seated" or "Standing/Moving"
        self.activity = "Idle"        # "Idle" / "Small movement" / "Moving" (per-box motion level)

    def update(self, centroid, frame_idx):
        self.positions.append(centroid)
        self.last_seen_frame = frame_idx


def variance_of_laplacian(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def classify_pose(box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w <= 0:
        return "unknown"
    return "Seated" if (h / w) < SEATED_ASPECT_RATIO else "Standing/Moving"


def classify_activity(diff_full, box, frame_w, frame_h):
    """How much a person's own bounding-box region changed vs the previous frame.
    This is a proxy for 'talking/fidgeting' (small, localized motion) vs actually
    walking around (large motion) vs sitting still (near-zero motion). It cannot
    detect talking specifically (that needs mouth/lip landmark tracking), but it's
    a fast, reliable stand-in for "how active is this person right now"."""
    if diff_full is None:
        return "Idle"
    x1, y1, x2, y2 = box
    bx1, by1 = max(0, int(x1)), max(0, int(y1))
    bx2, by2 = min(frame_w, int(x2)), min(frame_h, int(y2))
    if bx2 <= bx1 or by2 <= by1:
        return "Idle"
    patch = diff_full[by1:by2, bx1:bx2]
    changed_ratio = np.mean(patch > MOTION_DIFF_THRESHOLD)
    if changed_ratio >= ACTIVITY_LARGE_RATIO:
        return "Moving"
    if changed_ratio >= ACTIVITY_SMALL_RATIO:
        return "Small movement"
    return "Idle"


def draw_text(frame, text, pos, color=(255, 255, 255)):
    # black outline for readability, then colored fill
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def main(source, line_fraction):
    model = YOLO("yolov8n.pt")  # downloads automatically on first run

    cap_source = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = max(1, int(round(native_fps / SAMPLE_FPS)))

    prev_gray = None
    tracks = {}                 # id -> PersonTrack
    unique_entries = set()
    currently_present_ids = set()
    frame_idx = 0
    last_event = ""
    line_y = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % frame_interval != 0:
            continue  # sampling: process ~SAMPLE_FPS frames per second, not every frame

        h, w = frame.shape[:2]
        if line_y is None:
            line_y = int(h * line_fraction)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---- Frame quality ----
        blur_score = variance_of_laplacian(gray)
        is_blurry = blur_score < BLUR_THRESHOLD

        # ---- Motion detection (also reused below for per-person activity level) ----
        motion_detected = False
        diff_full = None
        if prev_gray is not None:
            diff_full = cv2.absdiff(prev_gray, gray)
            _, thresh = cv2.threshold(diff_full, MOTION_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
            thresh = cv2.dilate(thresh, None, iterations=2)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            motion_detected = any(cv2.contourArea(c) > MOTION_MIN_AREA for c in contours)

        # ---- Lights heuristic ----
        lights_on = np.mean(gray) > LIGHTS_ON_BRIGHTNESS

        # ---- Detection + tracking ----
        results = model.track(frame, persist=True, classes=[0], verbose=False)  # class 0 = person
        seen_ids_this_frame = set()

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, tid in zip(boxes, ids):
                x1, y1, x2, y2 = box
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                seen_ids_this_frame.add(tid)
                new_side = "in" if cy > line_y else "out"

                if tid not in tracks:
                    tracks[tid] = PersonTrack(tid, (cx, cy), new_side, frame_idx)
                else:
                    old_side = tracks[tid].side
                    if old_side == "out" and new_side == "in":
                        last_event = f"Entry detected (ID {tid})"
                        unique_entries.add(tid)
                        currently_present_ids.add(tid)
                    elif old_side == "in" and new_side == "out":
                        last_event = f"Exit detected (ID {tid})"
                        currently_present_ids.discard(tid)
                    tracks[tid].side = new_side
                    tracks[tid].update((cx, cy), frame_idx)

                tracks[tid].status = classify_pose((x1, y1, x2, y2))
                tracks[tid].activity = classify_activity(diff_full, (x1, y1, x2, y2), w, h)

                # box color reflects activity level: green=idle, blue=small movement
                # (talking/fidgeting proxy), red=moving. Seated/Standing label is the
                # graded output and is shown as text regardless of color.
                activity_color = {
                    "Idle": (0, 200, 0),             # green
                    "Small movement": (255, 100, 0),  # blue
                    "Moving": (0, 0, 255),            # red
                }[tracks[tid].activity]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), activity_color, 2)
                label = f"ID {tid} | {tracks[tid].status} | {tracks[tid].activity}"
                draw_text(frame, label, (int(x1), max(15, int(y1) - 8)), activity_color)

        prev_gray = gray

        # drop tracks that have been missing too long -> treat as exited
        for tid in list(tracks.keys()):
            if tid not in seen_ids_this_frame:
                if frame_idx - tracks[tid].last_seen_frame > EXIT_GRACE_FRAMES:
                    currently_present_ids.discard(tid)

        seated_count = sum(1 for t in tracks.values() if t.id in currently_present_ids and t.status == "Seated")
        moving_count = sum(1 for t in tracks.values() if t.id in currently_present_ids and t.status == "Standing/Moving")
        room_occupied = len(currently_present_ids) > 0

        # ---- overlay dashboard ----
        cv2.line(frame, (0, line_y), (w, line_y), (0, 0, 255), 1)
        lines = [
            f"Motion: {'Motion detected' if motion_detected else 'No motion'}",
            f"Currently present: {len(currently_present_ids)}",
            f"Unique entries so far: {len(unique_entries)}",
            f"Seated: {seated_count}   Standing/Moving: {moving_count}",
            f"Frame quality: {'Blurry - flag for review' if is_blurry else 'Clear'} ({blur_score:.0f})",
            f"Room: {'Occupied' if room_occupied else 'Empty'}",
            f"Last event: {last_event}",
        ]
        if (not room_occupied) and lights_on:
            lines.append("ALERT: lights on, room empty")

        for i, text in enumerate(lines):
            draw_text(frame, text, (10, 22 + i * 24))

        cv2.imshow("Smart Campus - Live", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="'0' for webcam, or a path to a video file")
    parser.add_argument("--line", type=float, default=0.5, help="entry/exit line as fraction of frame height")
    args = parser.parse_args()
    main(args.source, args.line)
