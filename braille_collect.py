import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

CAMERA_INDEX = 0
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
REQUESTED_FPS = 60
DEFAULT_VIDEO_FPS = 30
PRE_ROLL_SECONDS = 0.5
STOP_DELAY_SECONDS = 0.5
STOP_ZONE = "top"  # change to "bottom" to use the bottom 35% instead
STOP_ZONE_RATIO = 0.35
COLORS = {"blue": (255, 0, 0), "green": (0, 255, 0)}  # BGR


def click_color(cap, name):
    point = None

    def on_click(event, x, y, flags, param):
        nonlocal point
        if event == cv2.EVENT_LBUTTONDOWN:
            point = (x, y)

    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", on_click)

    while point is None:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Could not read camera during calibration")

        view = frame.copy()
        cv2.putText(view, f"Click the {name} marker", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, COLORS[name], 2)
        cv2.imshow("Calibration", view)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise RuntimeError("Calibration cancelled")

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = map(int, hsv[point[1], point[0]])
    lower = [max(h - 10, 0), max(s - 80, 0), max(v - 80, 0)]
    upper = [min(h + 10, 179), min(s + 80, 255), min(v + 80, 255)]
    return point, [h, s, v], lower, upper


def find_xy(hsv, lower, upper):
    mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
    mask = cv2.medianBlur(mask, 5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return "", "", 0, 0

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < 50:
        return "", "", area, 0

    m = cv2.moments(contour)
    if m["m00"] == 0:
        return "", "", area, 0

    return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]), area, 1


def detected_points(detections):
    points = []
    for x, y, area, detected in detections.values():
        if detected:
            points.append((x, y))
    return points


def stop_zone_limit(frame_height):
    if STOP_ZONE == "top":
        return frame_height * STOP_ZONE_RATIO
    if STOP_ZONE == "bottom":
        return frame_height * (1 - STOP_ZONE_RATIO)
    raise ValueError('STOP_ZONE must be "top" or "bottom"')


def is_in_stop_zone(y, frame_height):
    limit = stop_zone_limit(frame_height)
    if STOP_ZONE == "top":
        return y <= limit
    return y >= limit


def both_markers_detected(points):
    return len(points) == len(COLORS)


def should_start(detections, frame_height):
    points = detected_points(detections)
    if not both_markers_detected(points):
        return False
    return all(not is_in_stop_zone(y, frame_height) for _, y in points)


def should_stop(detections, frame_height):
    points = detected_points(detections)
    if not both_markers_detected(points):
        return False
    return all(is_in_stop_zone(y, frame_height) for _, y in points)


def save_metadata(path, ranges, saved_video_fps=""):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["camera_index", CAMERA_INDEX])
        writer.writerow(["frame_width", FRAME_WIDTH])
        writer.writerow(["frame_height", FRAME_HEIGHT])
        writer.writerow(["requested_fps", REQUESTED_FPS])
        writer.writerow(["saved_video_fps", saved_video_fps])
        writer.writerow(["pre_roll_seconds", PRE_ROLL_SECONDS])
        writer.writerow(["stop_delay_seconds", STOP_DELAY_SECONDS])
        writer.writerow(["stop_zone", STOP_ZONE])
        writer.writerow(["stop_zone_ratio", STOP_ZONE_RATIO])
        writer.writerow([])
        writer.writerow(["color", "click_x", "click_y", "h", "s", "v", "lower_h", "lower_s", "lower_v", "upper_h", "upper_s", "upper_v"])
        for name, r in ranges.items():
            writer.writerow([name, *r["point"], *r["hsv"], *r["lower"], *r["upper"]])


def estimate_fps(items):
    if len(items) < 2:
        return DEFAULT_VIDEO_FPS

    seconds = items[-1]["perf"] - items[0]["perf"]
    if seconds <= 0:
        return DEFAULT_VIDEO_FPS

    return max(1, min(REQUESTED_FPS, (len(items) - 1) / seconds))


def start_record(experiment_folder, record_number, first_item, saved_fps):
    stamp = first_item["now"].strftime("%Y%m%d_%H%M%S_%f")[:-3]
    folder = experiment_folder / f"trial_{record_number:03d}_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)

    h, w = first_item["view"].shape[:2]
    video_path = folder / f"record_{record_number:03d}_{stamp}.mp4"
    video = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), saved_fps, (w, h))

    files = {}
    writers = {}
    for name in COLORS:
        path = folder / f"record_{record_number:03d}_{stamp}_{name}_xy.csv"
        files[name] = path.open("w", newline="", encoding="utf-8")
        writers[name] = csv.writer(files[name])
        writers[name].writerow(["frame_index", "timestamp", "elapsed_seconds", "detected", "x", "y", "area"])

    print(f"Recording: {folder}")
    return {
        "folder": folder,
        "metadata_path": folder / f"record_{record_number:03d}_{stamp}_metadata.csv",
        "files": files,
        "writers": writers,
        "video": video,
        "start_time": first_item["now"],
        "saved_fps": saved_fps,
        "frame_index": 0,
    }


def write_record_item(record, item):
    elapsed = (item["now"] - record["start_time"]).total_seconds()
    for name, (x, y, area, detected) in item["detections"].items():
        if detected:
            row = [record["frame_index"], item["timestamp"], elapsed, 1, x, y, area]
        else:
            row = [record["frame_index"], item["timestamp"], elapsed, 0, "", "", area]
        record["writers"][name].writerow(row)

    record["video"].write(item["view"])
    record["frame_index"] += 1


def stop_record(record, ranges):
    if record is None:
        return

    record["video"].release()
    for f in record["files"].values():
        f.close()

    save_metadata(record["metadata_path"], ranges, record["saved_fps"])
    print(f"Saved: {record['folder']}")


cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, REQUESTED_FPS)

if not cap.isOpened():
    raise RuntimeError(f"Could not open camera {CAMERA_INDEX}")

experiment_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment_folder = Path("results") / f"experiment_{experiment_stamp}"
experiment_folder.mkdir(parents=True, exist_ok=True)
print(f"Experiment folder: {experiment_folder}")

ranges = {}
for name in COLORS:
    point, hsv, lower, upper = click_color(cap, name)
    ranges[name] = {"point": point, "hsv": hsv, "lower": lower, "upper": upper}
cv2.destroyWindow("Calibration")

save_metadata(experiment_folder / f"experiment_{experiment_stamp}_metadata.csv", ranges)

record = None
record_number = 0
stop_started_at = None
pre_buffer = deque(maxlen=int(REQUESTED_FPS * PRE_ROLL_SECONDS))

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = datetime.now()
        now_perf = time.perf_counter()
        timestamp = now.isoformat(timespec="milliseconds")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        view = frame.copy()
        detections = {}

        for name, r in ranges.items():
            detections[name] = find_xy(hsv, r["lower"], r["upper"])

        for name, color in COLORS.items():
            x, y, _, detected = detections[name]
            if detected:
                cv2.circle(view, (x, y), 8, color, -1)

        item = {
            "now": now,
            "timestamp": timestamp,
            "perf": now_perf,
            "view": view,
            "detections": detections,
        }
        start_now = should_start(detections, frame.shape[0])
        stop_now = should_stop(detections, frame.shape[0])

        if record is None:
            pre_buffer.append(item)
            if start_now:
                record_number += 1
                saved_fps = estimate_fps(list(pre_buffer))
                record = start_record(experiment_folder, record_number, pre_buffer[0], saved_fps)
                print(f"Video FPS: {saved_fps:.2f}")
                for old_item in pre_buffer:
                    write_record_item(record, old_item)
                pre_buffer.clear()
                stop_started_at = None
        else:
            write_record_item(record, item)

            if stop_now:
                if stop_started_at is None:
                    stop_started_at = now_perf
                elif now_perf - stop_started_at >= STOP_DELAY_SECONDS:
                    stop_record(record, ranges)
                    record = None
                    stop_started_at = None
                    pre_buffer.clear()
            else:
                stop_started_at = None

        cv2.imshow("Camera", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    stop_record(record, ranges)
    cap.release()
    cv2.destroyAllWindows()
