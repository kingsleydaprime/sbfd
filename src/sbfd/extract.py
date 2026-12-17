"""Extract skeletons with a pose estimator and save one .npz file per video.

Two estimators, chosen with --estimator:

    mediapipe  MediaPipe BlazePose (PoseLandmarker), the lightweight one. 33 joints.
               Variants: lite (default), full, heavy.
    rtmpose    RTMPose via rtmlib, the accurate one. Two steps per frame: a YOLOX person
               detector, then RTMPose on the person found. 17 joints (COCO order).
               Variants: lightweight, balanced (default), performance.

Run from the project root (examples):

    # one video
    uv run python -m sbfd.extract --input data/raw/urfd/fall-01-cam0.mp4 --dataset urfd

    # every video under a folder, with RTMPose
    uv run python -m sbfd.extract --input data/raw/urfd --dataset urfd --estimator rtmpose

    # folders of image frames, one folder per sequence (UP-Fall style)
    uv run python -m sbfd.extract --input data/raw/upfall --dataset upfall --images --fps 18

Output:
    data/skeletons/<estimator>_<variant>/<dataset>/<video_id>.npz

Each .npz holds the RAW estimator output for every joint the estimator gives.
Choosing the 13 joints we use happens later, in preprocess.py, by joint name.
"""

from __future__ import annotations

import argparse
import os
import time
import urllib.request
from contextlib import contextmanager
from importlib.metadata import version as package_version
from pathlib import Path

import cv2
import numpy as np

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


# ---------------------------------------------------------------- MediaPipe

MP_BASE = "https://storage.googleapis.com/mediapipe-models/pose_landmarker"
MP_MODEL_URLS = {
    "lite": f"{MP_BASE}/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": f"{MP_BASE}/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": f"{MP_BASE}/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}

MP_JOINT_NAMES = [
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


class MediaPipeEstimator:
    """MediaPipe PoseLandmarker in VIDEO mode (tracks between frames)."""

    name = "mediapipe"
    variants = ("lite", "full", "heavy")
    default_variant = "lite"
    joint_names = MP_JOINT_NAMES
    # Third value per joint is MediaPipe's visibility, from 0 to 1.
    confidence = "visibility (0 to 1)"

    def __init__(self, variant: str, weights_dir: Path, device: str):
        import mediapipe as mp

        self.mp = mp
        self.variant = variant
        self.version = mp.__version__
        self.model_path = self._ensure_model(weights_dir)

    def _ensure_model(self, weights_dir: Path) -> Path:
        """Return the path of the model file, downloading it the first time."""
        path = weights_dir / f"pose_landmarker_{self.variant}.task"
        if not path.exists():
            weights_dir.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {self.variant} model to {path} ...")
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(MP_MODEL_URLS[self.variant], part)
            part.replace(path)
        return path

    @contextmanager
    def sequence(self):
        """Yield a function run(bgr, ts_ms) -> (keypoints, people) for one video.

        A new landmarker per video: in VIDEO mode it tracks between frames and
        needs timestamps that start again from zero for every new video.
        """
        mp = self.mp
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
        )
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:

            def run(bgr: np.ndarray, ts_ms: int):
                h, w = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, ts_ms)
                kp = empty_frame(len(MP_JOINT_NAMES))
                if result.pose_landmarks:
                    for j, lm in enumerate(result.pose_landmarks[0]):
                        kp[j] = (lm.x * w, lm.y * h, lm.visibility)
                return kp, len(result.pose_landmarks)

            yield run


# ---------------------------------------------------------------- RTMPose

# COCO-17 order, which is what RTMPose (body7) outputs.
COCO17_JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


class RTMPoseEstimator:
    """YOLOX person detector + RTMPose, run as two steps so a missed person shows as missing.

    rtmlib's ready-made Body() is not used on purpose: when the detector finds nobody,
    RTMPose falls back to the whole image and still returns a skeleton, so a frame with
    no person would look like a detection. Here, no box means no skeleton (NaN).
    """

    name = "rtmpose"
    variants = ("lightweight", "balanced", "performance")
    default_variant = "balanced"
    joint_names = COCO17_JOINT_NAMES
    # SimCC peak value. Higher means more sure, but it is NOT a probability
    # and can go above 1, so thresholds tuned on MediaPipe do not carry over.
    confidence = "simcc score (not 0 to 1)"

    def __init__(self, variant: str, weights_dir: Path, device: str):
        # rtmlib downloads its models to $TORCH_HOME/hub. Point it at weights/ so
        # every model this project uses sits in one place (and stays out of git).
        os.environ["TORCH_HOME"] = str((weights_dir / "rtmlib").resolve())
        from rtmlib import YOLOX, Body, RTMPose

        cfg = Body.MODE[variant]  # same detector + pose pairs as rtmlib's Body()
        self.variant = variant
        self.version = package_version("rtmlib")
        self.det_model = YOLOX(cfg["det"], model_input_size=cfg["det_input_size"],
                               backend="onnxruntime", device=device)
        self.pose_model = RTMPose(cfg["pose"], model_input_size=cfg["pose_input_size"],
                                  backend="onnxruntime", device=device)

    @contextmanager
    def sequence(self):
        """No per-video state: each frame is detected from scratch."""
        yield self._run

    def _run(self, bgr: np.ndarray, ts_ms: int):
        boxes = np.asarray(self.det_model(bgr)).reshape(-1, 4)
        kp = empty_frame(len(COCO17_JOINT_NAMES))
        if len(boxes) == 0:
            return kp, 0
        # Keep one person, the largest box (UP-Fall, URFD and Le2i have one subject).
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best = boxes[int(np.argmax(areas))]
        keypoints, scores = self.pose_model(bgr, bboxes=[best])
        kp[:, :2] = keypoints[0]
        kp[:, 2] = scores[0]
        return kp, len(boxes)


ESTIMATORS = {e.name: e for e in (MediaPipeEstimator, RTMPoseEstimator)}


# ---------------------------------------------------------------- shared

def empty_frame(n_joints: int) -> np.ndarray:
    """A frame with no person: x, y NaN and confidence 0."""
    kp = np.full((n_joints, 3), np.nan, dtype=np.float32)
    kp[:, 2] = 0.0
    return kp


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


def extract_one(source: Path, estimator, fps_override: float | None) -> dict:
    """Run the pose estimator over one video or image folder."""
    fps, frames = read_frames(source, fps_override)
    keypoints, people, ms_per_frame = [], [], []
    width = height = None
    last_ts = -1
    with estimator.sequence() as run:
        for i, bgr in enumerate(frames):
            if width is None:
                height, width = bgr.shape[:2]
            ts = max(int(i * 1000 / fps), last_ts + 1)  # must keep increasing
            last_ts = ts

            # Timed: everything the estimator does for one frame
            # (for RTMPose that is the detector and the pose model together).
            t0 = time.perf_counter()
            kp, n_people = run(bgr, ts)
            ms_per_frame.append((time.perf_counter() - t0) * 1000.0)

            keypoints.append(kp)
            people.append(n_people)

    if not keypoints:
        raise ValueError(f"no frames read from {source}")
    kp = np.stack(keypoints)
    return {
        "keypoints": kp,  # (frames, joints, 3): x_px, y_px, confidence
        "detected": ~np.isnan(kp[:, 0, 0]),  # (frames,)
        "people": np.asarray(people, dtype=np.int16),  # persons found per frame (before keeping one)
        "ms_per_frame": np.asarray(ms_per_frame, dtype=np.float32),
        "fps": np.float32(fps),
        "width": np.int32(width),
        "height": np.int32(height),
    }


def save(out_path: Path, data: dict, estimator, source: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            **data,
            joint_names=np.array(estimator.joint_names),
            estimator=estimator.name,
            variant=estimator.variant,
            version=estimator.version,
            confidence=estimator.confidence,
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
    ap.add_argument("--dataset", required=True, help="dataset name, e.g. urfd, upfall, le2i")
    ap.add_argument("--estimator", default="mediapipe", choices=sorted(ESTIMATORS))
    ap.add_argument("--variant", default=None,
                    help="mediapipe: lite (default), full, heavy; rtmpose: lightweight, balanced (default), performance")
    ap.add_argument("--device", default="cpu", help="rtmpose only: cpu or cuda")
    ap.add_argument("--out", type=Path, default=Path("data/skeletons"))
    ap.add_argument("--weights-dir", type=Path, default=Path("weights"))
    ap.add_argument("--fps", type=float, default=None, help="frame rate; required for image folders, optional override for videos")
    ap.add_argument("--images", action="store_true", help="each folder of images is one sequence")
    ap.add_argument("--overwrite", action="store_true", help="redo files that already exist")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N sequences (for testing)")
    args = ap.parse_args()

    cls = ESTIMATORS[args.estimator]
    variant = args.variant or cls.default_variant
    if variant not in cls.variants:
        raise SystemExit(f"--variant for {cls.name} must be one of: {', '.join(cls.variants)}")
    if not args.input.exists():
        raise SystemExit(f"input not found: {args.input}")
    sources = discover(args.input, args.images)
    if args.limit:
        sources = sources[: args.limit]
    if not sources:
        raise SystemExit("nothing to process (use --images for folders of image frames)")

    estimator = cls(variant, args.weights_dir, args.device)
    out_dir = args.out / f"{cls.name}_{variant}" / args.dataset
    print(f"{len(sources)} sequence(s) -> {out_dir}")

    done = skipped = failed = 0
    for n, (vid, source) in enumerate(sources, 1):
        out_path = out_dir / f"{vid}.npz"
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            data = extract_one(source, estimator, args.fps)
            save(out_path, data, estimator, source)
        except Exception as err:  # keep going; report at the end
            failed += 1
            print(f"[{n}/{len(sources)}] FAILED {vid}: {err}")
            continue
        done += 1
        frames = len(data["detected"])
        rate = data["detected"].mean()
        multi = (data["people"] > 1).mean()
        ms = float(data["ms_per_frame"].mean())
        extra = f", >1 person in {multi:.0%}" if multi else ""
        print(f"[{n}/{len(sources)}] {vid}: {frames} frames, person found in {rate:.0%}{extra}, {ms:.1f} ms/frame")

    print(f"done {done}, skipped {skipped}, failed {failed}")


if __name__ == "__main__":
    main()
