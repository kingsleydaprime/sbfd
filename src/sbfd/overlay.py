"""Draw saved skeletons on top of the source video, to check extraction by eye.

    uv run python -m sbfd.overlay --npz data/skeletons/mediapipe_lite/urfd/fall-01-cam0.npz
    uv run python -m sbfd.overlay --npz data/skeletons/rtmpose_balanced/urfd/fall-01-cam0.npz

Writes <name>_overlay.mp4 next to the .npz file and prints where detection is missing.
Frames with no person found get a red border and the text "NO DETECTION".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

# Bones by joint name, so the same list works for MediaPipe (33 joints) and
# RTMPose (17, COCO order). A bone is drawn only if both joints exist in the file.
EDGES = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_heel"), ("left_heel", "left_foot_index"),
    ("right_ankle", "right_heel"), ("right_heel", "right_foot_index"),
    ("nose", "left_shoulder"), ("nose", "right_shoulder"),
]
# Below this confidence a joint is not drawn. Both are 0.5: MediaPipe's visibility
# runs 0 to 1; RTMPose's score is not a probability, and 0.5 is rtmlib's own default.
MIN_CONF = {"mediapipe": 0.5, "rtmpose": 0.5}


def frames_of(source: Path):
    if source.is_dir():
        for f in sorted(p for p in source.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}):
            yield cv2.imread(str(f))
    else:
        cap = cv2.VideoCapture(str(source))
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            yield fr
        cap.release()


def runs_of_missing(detected: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, d in enumerate(detected):
        if not d and start is None:
            start = i
        if d and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(detected) - 1))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True, type=Path)
    ap.add_argument("--source", type=Path, default=None, help="override the video path stored in the .npz")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    d = np.load(args.npz)
    kp, detected, fps = d["keypoints"], d["detected"], float(d["fps"])
    index = {str(n): i for i, n in enumerate(d["joint_names"])}
    edges = [(index[a], index[b]) for a, b in EDGES if a in index and b in index]
    min_conf = MIN_CONF.get(str(d["estimator"]), 0.5)
    source = args.source or Path(str(d["source_video"]))
    if not source.exists():
        raise SystemExit(f"source not found: {source} (pass --source)")
    out = args.out or args.npz.with_name(args.npz.stem + "_overlay.mp4")

    print(f"{len(detected)} frames, person found in {detected.mean():.0%}")
    for a, b in runs_of_missing(detected):
        print(f"  no detection: frames {a} to {b} ({b - a + 1} frames, {a / fps:.1f}s to {(b + 1) / fps:.1f}s)")

    writer = None
    for i, frame in enumerate(frames_of(source)):
        if i >= len(kp):
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if detected[i]:
            pts = kp[i]
            for a, b in edges:
                if pts[a, 2] > min_conf and pts[b, 2] > min_conf:
                    cv2.line(frame, tuple(int(v) for v in pts[a, :2]), tuple(int(v) for v in pts[b, :2]), (0, 255, 0), 2)
            for x, y, v in pts:
                if v > min_conf:
                    cv2.circle(frame, (int(x), int(y)), 3, (0, 200, 255), -1)
        else:
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), 6)
            cv2.putText(frame, "NO DETECTION", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(frame, f"frame {i}", (10, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        writer.write(frame)
    if writer:
        writer.release()
    print(f"saved {out}")


if __name__ == "__main__":
    main()
