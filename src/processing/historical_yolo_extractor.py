#!/usr/bin/env python
"""YOLO11-only keypoint extraction + anonymized release copies, in one decoding pass.

For every squat source video listed in private/source_file_inventory_private.csv:

1. Runs Ultralytics YOLO11 pose on every frame (no MediaPipe, no fusion, no smoothing) and
   writes all 17 COCO keypoints (x, y, confidence) for the selected person plus raw 2-D knee
   angles to release_candidate/keypoints_yolo11/<video>_yolo11_keypoints.csv.
2. Blurs the head region of EVERY detected person (derived from YOLO head keypoints, with a
   bounding-box fallback and a short hold-over) and writes an H.264 copy with no audio stream
   and no container metadata to release_candidate/videos/<video>_anon.mp4.
3. Writes a QC contact sheet per video for mandatory human privacy review.

All settings, model hash and package versions are logged to release_candidate/run_log.json.
Source videos are opened read-only and never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
INVENTORY = ROOT / "private" / "source_file_inventory_private.csv"
OUT = ROOT / "release_candidate"

KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
HEAD_IDX = [0, 1, 2, 3, 4]

SETTINGS = {
    "model_file": "yolo11n-pose.pt",
    "imgsz": 640,
    "conf": 0.25,
    "iou": 0.7,
    "device": "cpu",
    "batch_frames": 8,
    "person_selection": "detection with the highest person-box confidence in each frame "
                        "(largest-area selection was rejected: it picked curtain false positives)",
    "keypoint_postprocessing": "none (raw model output; no smoothing, interpolation or fusion)",
    "knee_angle_definition": "2-D interior angle hip-knee-ankle in image pixels, degrees; "
                             "NaN when any of the three keypoints has confidence < 0.5",
    "knee_angle_min_keypoint_conf": 0.5,
    "head_keypoint_min_conf": 0.3,
    "head_box_scale": "square of side max(2.2 x head-keypoint spread, 0.20 x person-box height, 0.14 x frame height), "
                      "centred on the head keypoints; extends 0.65 side above and 0.75 side below the centre "
                      "(whole head incl. hair, ears and chin, also in profile and while squatting)",
    "head_fallback": "top 22% of person box when no head keypoint passes the threshold",
    "blur_hold_frames": 25,
    "blur_method": "pixelate (block 1/12 of region) then Gaussian blur, elliptical mask",
    "encoder": "libx264 -crf 18 -preset veryfast -pix_fmt yuv420p; audio removed (-an); "
               "container metadata removed (-map_metadata -1 -map_chapters -1 -fflags +bitexact)",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def knee_angle(kp: np.ndarray, hip: int, knee: int, ankle: int, min_conf: float) -> float:
    if min(kp[hip, 2], kp[knee, 2], kp[ankle, 2]) < min_conf:
        return math.nan
    a, b, c = kp[hip, :2], kp[knee, :2], kp[ankle, :2]
    va, vc = a - b, c - b
    denom = np.linalg.norm(va) * np.linalg.norm(vc)
    if denom == 0:
        return math.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(va, vc) / denom, -1.0, 1.0))))


def head_box(kp: np.ndarray, box: np.ndarray, w: int, h: int) -> tuple[tuple[int, int, int, int], str]:
    x1, y1, x2, y2 = box
    person_h = max(1.0, y2 - y1)
    pts = kp[HEAD_IDX]
    good = pts[pts[:, 2] >= SETTINGS["head_keypoint_min_conf"]]
    if len(good):
        cx, cy = good[:, 0].mean(), good[:, 1].mean()
        spread = max(np.ptp(good[:, 0]) if len(good) > 1 else 0, np.ptp(good[:, 1]) if len(good) > 1 else 0)
        side = max(2.2 * spread, 0.20 * person_h, 0.14 * h)
        bx = (cx - side / 2, cy - side * 0.65, cx + side / 2, cy + side * 0.75)
        source = "keypoints"
    else:
        bx = (x1, y1 - 0.03 * person_h, x2, y1 + 0.22 * person_h)
        source = "bbox_fallback"
    bx = (int(max(0, bx[0])), int(max(0, bx[1])), int(min(w, bx[2])), int(min(h, bx[3])))
    return bx, source


def blur(frame: np.ndarray, bx: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = bx
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    roi = frame[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    small = cv2.resize(roi, (max(1, rw // 12), max(1, rh // 12)), interpolation=cv2.INTER_LINEAR)
    pix = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    k = max(3, (min(rw, rh) // 4) | 1)
    pix = cv2.GaussianBlur(pix, (k, k), 0)
    mask = np.zeros((rh, rw), np.uint8)
    cv2.ellipse(mask, (rw // 2, rh // 2), (rw // 2, rh // 2), 0, 0, 360, 255, -1)
    roi[mask > 0] = pix[mask > 0]


def open_writer(path: Path, w: int, h: int, fps: str) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", fps, "-i", "-",
        "-an", "-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact",
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-flags", "+bitexact", "-movflags", "+faststart", str(path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def process(model, row: pd.Series, args) -> dict:
    name = row["original_video_name"]
    src = Path(row["source_video_path"])
    kp_csv = OUT / "keypoints_yolo11" / f"{name}_yolo11_keypoints.csv"
    vid_out = OUT / "videos" / f"{name}_anon.mp4"
    if kp_csv.exists() and (args.skip_video or vid_out.exists()) and not args.overwrite:
        return {"video": name, "status": "skipped_existing"}

    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps_str = "25" if abs(fps - 25) < 1e-3 else f"{fps:.6f}"
    writer = None if args.skip_video else open_writer(vid_out.with_suffix(".partial.mp4"), w, h, fps_str)

    rows, qc_frames = [], {}
    counts = {"frames": 0, "frames_with_person": 0, "blur_keypoints": 0, "blur_bbox_fallback": 0,
              "blur_held": 0, "frames_no_blur": 0, "max_persons": 0}
    last_boxes, since_last = [], 10**9
    frame_idx = 0
    t0 = time.time()
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    qc_targets = set(np.linspace(0, max(0, total - 1), 6).astype(int).tolist())

    while True:
        batch = []
        for _ in range(SETTINGS["batch_frames"]):
            ok, frame = cap.read()
            if not ok:
                break
            batch.append(frame)
        if not batch:
            break
        results = model.predict(batch, imgsz=SETTINGS["imgsz"], conf=SETTINGS["conf"], iou=SETTINGS["iou"],
                                device=SETTINGS["device"], verbose=False)
        for frame, res in zip(batch, results):
            rec = {"frame_number": frame_idx, "timestamp_s": round(frame_idx / fps, 4)}
            boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
            bconf = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros(0)
            kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else np.zeros((0, 17, 3))
            n = len(boxes)
            rec["n_persons_detected"] = n
            counts["max_persons"] = max(counts["max_persons"], n)
            frame_boxes, sources = [], []
            if n:
                counts["frames_with_person"] += 1
                sel = int(np.argmax(bconf))
                kp = kps[sel]
                rec.update({"bbox_x1": boxes[sel, 0], "bbox_y1": boxes[sel, 1], "bbox_x2": boxes[sel, 2],
                            "bbox_y2": boxes[sel, 3], "bbox_conf": bconf[sel]})
                for j, k in enumerate(KEYPOINTS):
                    rec[f"{k}_x"], rec[f"{k}_y"], rec[f"{k}_conf"] = kp[j, 0], kp[j, 1], kp[j, 2]
                mc = SETTINGS["knee_angle_min_keypoint_conf"]
                rec["left_knee_angle_deg"] = knee_angle(kp, 11, 13, 15, mc)
                rec["right_knee_angle_deg"] = knee_angle(kp, 12, 14, 16, mc)
                for i in range(n):  # blur every detected person, not only the selected one
                    bx, srcname = head_box(kps[i], boxes[i], w, h)
                    frame_boxes.append(bx)
                    sources.append(srcname)
            else:
                rec.update({"bbox_x1": np.nan, "bbox_y1": np.nan, "bbox_x2": np.nan, "bbox_y2": np.nan,
                            "bbox_conf": np.nan, "left_knee_angle_deg": np.nan, "right_knee_angle_deg": np.nan})
                for k in KEYPOINTS:
                    rec[f"{k}_x"] = rec[f"{k}_y"] = rec[f"{k}_conf"] = np.nan
            rows.append(rec)

            if writer is not None:
                if frame_boxes:
                    last_boxes, since_last = frame_boxes, 0
                    status = "bbox_fallback" if "bbox_fallback" in sources else "keypoints"
                elif since_last < SETTINGS["blur_hold_frames"] and last_boxes:
                    frame_boxes, status = last_boxes, "held"
                    since_last += 1
                else:
                    status = "none"
                    since_last += 1
                for bx in frame_boxes:
                    blur(frame, bx)
                counts[{"keypoints": "blur_keypoints", "bbox_fallback": "blur_bbox_fallback",
                        "held": "blur_held", "none": "frames_no_blur"}[status]] += 1
                rows[-1]["blur_status"] = status
                writer.stdin.write(frame.tobytes())
                if frame_idx in qc_targets:
                    qc_frames[frame_idx] = cv2.resize(frame, (480, int(480 * h / w)))
            frame_idx += 1
            counts["frames"] += 1
    cap.release()

    pd.DataFrame(rows).to_csv(kp_csv, index=False, float_format="%.3f")
    if writer is not None:
        writer.stdin.close()
        rc = writer.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed for {name}")
        vid_out.with_suffix(".partial.mp4").replace(vid_out)
        if qc_frames:
            tiles = [cv2.putText(img.copy(), f"{name} f{fi}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                 (0, 0, 255), 2) for fi, img in sorted(qc_frames.items())]
            while len(tiles) % 3:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
            cv2.imwrite(str(OUT / "qc_contact_sheets" / f"{name}_qc.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])

    counts.update({"video": name, "status": "done", "seconds": round(time.time() - t0, 1),
                   "provisional_group": row["participant_id"], "camera_view_auto": row["camera_view"]})
    print(f"{name}: {counts['frames']} frames in {counts['seconds']} s, "
          f"no-blur frames={counts['frames_no_blur']}, fallback={counts['blur_bbox_fallback']}", flush=True)
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="process only these MVI names")
    ap.add_argument("--skip-video", action="store_true", help="keypoints only, no anonymized copy")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    for sub in ("keypoints_yolo11", "videos", "qc_contact_sheets"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    import torch
    import ultralytics
    from ultralytics import YOLO

    model_path = PROJECT / SETTINGS["model_file"]
    model = YOLO(str(model_path))
    torch.set_num_threads(max(1, (torch.get_num_threads())))

    inv = pd.read_csv(INVENTORY).sort_values("original_video_name")
    if args.only:
        inv = inv[inv["original_video_name"].isin(args.only)]

    log = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "settings": SETTINGS,
        "model_sha256": sha256(model_path),
        "versions": {"python": sys.version.split()[0], "ultralytics": ultralytics.__version__,
                     "torch": torch.__version__, "opencv": cv2.__version__, "numpy": np.__version__,
                     "platform": platform.platform()},
        "videos": [],
    }
    summary_path = OUT / "run_summary.csv"
    done = []
    for _, row in inv.iterrows():
        res = process(model, row, args)
        done.append(res)
        pd.DataFrame(done).to_csv(summary_path, index=False)
    log["videos"] = done
    log["finished_utc"] = datetime.now(timezone.utc).isoformat()
    log_path = OUT / ("run_log.json" if not args.only else "run_log_partial.json")
    log_path.write_text(json.dumps(log, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
