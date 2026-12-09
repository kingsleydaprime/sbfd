"""Extract skeletons with MediaPipe PoseLandmarker and save one .npz file per video.

Run from the project root (examples):

    # one video
    uv run python -m sbfd.extract --input data/raw/urfd/fall-01-cam0.mp4 --dataset urfd

    # every video under a folder
    uv run python -m sbfd.extract --input data/raw/urfd --dataset urfd

    # folders of image frames, one folder per sequence (UP-Fall style)
    uv run python -m sbfd.extract --input data/raw/upfall --dataset upfall --images --fps 18

Output:
    data/skeletons/mediapipe_<variant>/<dataset>/<video_id>.npz

Each .npz holds the RAW estimator output for all 33 MediaPipe landmarks.
Choosing the 13 joints we use happens later, in preprocess.py.
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

BASE = "https://storage.googleapis.com/mediapipe-models/pose_landmarker"
MODEL_URLS = {
    "lite": f"{BASE}/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": f"{BASE}/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": f"{BASE}/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

JOINT_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


def ensure_model(variant: str, weights_dir: Path) -> Path:
    """Return the path of the model file, downloading it the first time."""
    path = weights_dir / f"pose_landmarker_{variant}.task"
    if not path.exists():
        weights_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {variant} model to {path} ...")
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[variant], part)
        part.replace(path)
    return path


def read_frames(source: Path, fps_override: float | None):
    """Return (fps, iterator of BGR frames) for a video file or a folder of images."""
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise ValueError(f"no images in {source}")
        if not fps_override:
            raise ValueError("--fps is required for image folders")

        def from_images():
            for f in files:
                img = cv2.imread(str(f))
                if img is None:
                    raise ValueError(f"cannot read image {f}")
                yield img

        return float(fps_override), from_images()

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {source}")
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        cap.release()
        raise ValueError(f"no frame rate in {source}; pass --fps")

    def from_video():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        finally:
            cap.release()

    return float(fps), from_video()


def extract_one(source: Path, model_path: Path, fps_override: float | None) -> dict:
    """Run the pose estimator over one video or image folder."""
    fps, frames = read_frames(source, fps_override)
    # A new landmarker per video: in VIDEO mode it tracks between frames and
    # needs timestamps that start again from zero for every new video.
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
    )
    keypoints, ms_per_frame = [], []
    width = height = None
    last_ts = -1
    with PoseLandmarker.create_from_options(options) as landmarker:
        for i, bgr in enumerate(frames):
            h, w = bgr.shape[:2]
            if width is None:
                width, height = w, h
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(int(i * 1000 / fps), last_ts + 1)  # must keep increasing
            last_ts = ts

            t0 = time.perf_counter()
            result = landmarker.detect_for_video(image, ts)
            ms_per_frame.append((time.perf_counter() - t0) * 1000.0)

            # x, y in pixels; third value is MediaPipe's visibility (0 to 1).
            # Frames with no person found stay NaN with confidence 0.
            frame_kp = np.full((len(JOINT_NAMES), 3), np.nan, dtype=np.float32)
            frame_kp[:, 2] = 0.0
            if result.pose_landmarks:
                for j, lm in enumerate(result.pose_landmarks[0]):
                    frame_kp[j] = (lm.x * w, lm.y * h, lm.visibility)
            keypoints.append(frame_kp)

    if not keypoints:
        raise ValueError(f"no frames read from {source}")
    kp = np.stack(keypoints)
    return {
        "keypoints": kp,  # (frames, 33, 3): x_px, y_px, visibility
        "detected": ~np.isnan(kp[:, 0, 0]),  # (frames,)
        "ms_per_frame": np.asarray(ms_per_frame, dtype=np.float32),
        "fps": np.float32(fps),
        "width": np.int32(width),
        "height": np.int32(height),
    }


def save(out_path: Path, data: dict, variant: str, source: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            **data,
            joint_names=np.array(JOINT_NAMES),
            estimator="mediapipe",
            variant=variant,
            version=mp.__version__,
            source_video=str(source),
        )
    tmp.replace(out_path)


def video_id(path: Path, root: Path) -> str:
    """Name from the path under the input folder, so ids are unique."""
    rel = path.relative_to(root)
    return "__".join(rel.parts) if rel.parts else root.name


def discover(input_path: Path, images_mode: bool) -> list[tuple[str, Path]]:
    if input_path.is_file():
        return [(input_path.stem, input_path)]
    found = []
    if images_mode:
        folders = {p.parent for p in input_path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES}
        for d in sorted(folders):
            found.append((video_id(d, input_path), d))
    else:
        files = (p for p in input_path.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
        for f in sorted(files):
            found.append((video_id(f.with_suffix(""), input_path), f))
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path, help="video file, folder of videos, or (with --images) folder of image folders")
    ap.add_argument("--dataset", required=True, help="dataset name, e.g. urfd, upfall, le2i, ward_like")
    ap.add_argument("--variant", default="lite", choices=sorted(MODEL_URLS))
    ap.add_argument("--out", type=Path, default=Path("data/skeletons"))
    ap.add_argument("--weights-dir", type=Path, default=Path("weights"))
    ap.add_argument("--fps", type=float, default=None, help="frame rate; required for image folders, optional override for videos")
    ap.add_argument("--images", action="store_true", help="each folder of images is one sequence")
    ap.add_argument("--overwrite", action="store_true", help="redo files that already exist")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N sequences (for testing)")
    args = ap.parse_args()

    if not args.input.exists():
        raise SystemExit(f"input not found: {args.input}")
    sources = discover(args.input, args.images)
    if args.limit:
        sources = sources[: args.limit]
    if not sources:
        raise SystemExit("nothing to process (use --images for folders of image frames)")

    model_path = ensure_model(args.variant, args.weights_dir)
    out_dir = args.out / f"mediapipe_{args.variant}" / args.dataset
    print(f"{len(sources)} sequence(s) -> {out_dir}")

    done = skipped = failed = 0
    for n, (vid, source) in enumerate(sources, 1):
        out_path = out_dir / f"{vid}.npz"
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            data = extract_one(source, model_path, args.fps)
            save(out_path, data, args.variant, source)
        except Exception as err:  # keep going; report at the end
            failed += 1
            print(f"[{n}/{len(sources)}] FAILED {vid}: {err}")
            continue
        done += 1
        frames = len(data["detected"])
        rate = data["detected"].mean()
        ms = float(data["ms_per_frame"].mean())
        print(f"[{n}/{len(sources)}] {vid}: {frames} frames, person found in {rate:.0%}, {ms:.1f} ms/frame")

    print(f"done {done}, skipped {skipped}, failed {failed}")


if __name__ == "__main__":
    main()
