# Chapter 3: Methodology

## 3.1 System Overview

> NOTE: Pipeline diagram (figure needed): video → pose estimator → skeleton file (.npz) → preprocessing → classifier → fall / not fall.

## 3.2 Datasets

> NOTE: The table in `project-details.md` §5: UP-Fall (train/val/test), URFD, Le2i, ward-like (test only).
> NOTE: Ward-like test dropped from the objectives (supervisor, 2 Dec 2026): not fully feasible. Instead, the system will be tried live on a real person (a demonstration, not an objective). Written consent from every volunteer before recording.
> NOTE: UP-Fall camera data is PNG frames, not video. **Confirmed 25 Nov 2026** (Subject1 Activity1 Trial1 Camera1). Downloads are per subject → activity → trial, with separate zips for Camera1 and Camera2, plus one CSV per trial.
> NOTE: UP-Fall frame file names are timestamps (e.g. `2018-07-04T12_04_17.738369.png`), and each one matches a row of the trial CSV. S1A1T1: 195 frames over 9.88 s ≈ **19.6 fps**, gaps not constant (≈46–52 ms). The "about 18 fps" in the literature does not match this trial: measure per trial, and consider using the real timestamps instead of one fixed fps.
> NOTE: UP-Fall **has per-frame labels**: last CSV column (`Tag`) gives the activity at each timestamp. S1A1T1 (falling forward using hands): 58 rows tag 7 (standing), 54 rows tag 1 (falling), 83 rows tag 11 (lying). So no hand-labelling needed for UP-Fall; the fall period is the tag-1 rows. Tag→activity list is not on the dataset page; take it from the dataset paper (Martínez-Villaseñor et al., 2019, *Sensors* 19(9), 1988): 1 falling forward using hands, 2 falling forward using knees, 3 falling backwards, 4 falling sideward, 5 falling sitting in empty chair, 6 walking, 7 standing, 8 sitting, 9 picking up an object, 10 jumping, 11 laying. **Check against the paper's table before using.**
> NOTE: UP-Fall missing data (dataset page): Subject 8, Activity 11, Trials 2 and 3 unavailable. The paper's Table 7 (Martínez-Villaseñor et al., 2019) also lists Subject 6, Activity 10, Trial 2 missing for Camera 2 only. So **559** trials from Camera 1, **558** from Camera 2, **1,117** camera clips, not 1,122. (Checked 2 Dec 2026.) Other missing items are wearable sensors (Neurosky S2 A5; right-pocket IMU S5, S9), which this project doesn't use.
> NOTE: UP-Fall licence: page says "publicly available"; no licence or terms of use seen yet. Still to confirm.
> NOTE: Le2i daily-activity count is disputed (48 vs 79). Count after download.
> NOTE: URFD files per sequence (from the dataset page, checked 11 Nov 2026): `*-cam0.mp4` is a **preview composite (depth | RGB side by side)** and is not used as input. Input is `*-cam0-rgb.zip` (RGB PNG frames). Also `*-cam0-d.zip` (depth PNG16), `*-data.csv` (frame number, ms since start, accelerometer), `*-acc.csv`. Falls have cam0 + cam1; ADLs have cam0 only, so use **cam0** for both to keep the view the same.
> NOTE: URFD frame rate is not stated on the page; derived from the ms column of `*-data.csv` (25 Nov 2026): fall-01 160 frames over 5305 ms, fall-02 110 frames over 3637 ms, both 33.4 ms per frame ≈ **30 fps**. Formula: fps = (frames − 1) ÷ (last ms − first ms) × 1000. adl-01/02 not yet checked.
> NOTE: URFD per-frame labels: `urfall-cam0-falls.csv` and `urfall-cam0-adls.csv`, with label −1 = not lying, 0 = temporary pose (transition), 1 = lying on ground. These are lying labels, not fall labels: decide how they map to window labels (e.g. fall = window containing the 0→1 transition). Record it in the protocol.
> NOTE (resolved 9 Dec 2026, `docs/protocol.md` §4): URFD fall frames = label 0 in **fall clips only**; in daily-activity clips every frame is not fall. Lying (label 1) is not fall. The window rule in §5 of the protocol then applies.
> NOTE: URFD: CC BY-NC-SA 4.0. UP-Fall and Le2i licences **unverified**.

## 3.3 Software Environment

> NOTE: Python 3.14.10, mediapipe 1.2.2, opencv-python 5.0.0, numpy 2.5.4 (checked 10 Nov 2026 with `uv run python -c ...`). Dependencies pinned in `uv.lock`.
> NOTE: Hardware for development: laptop CPU (model to record). Edge hardware: pending supervisor.

## 3.4 Skeleton Extraction

> NOTE: MediaPipe PoseLandmarker, VIDEO running mode (tracks between frames), `num_poses=1`, one new landmarker per video so timestamps restart at 0.
> NOTE: All 33 landmarks saved raw (pixel x, pixel y, visibility). Joint selection happens in preprocessing, so extraction never has to be rerun when the joint set changes.
> NOTE: Frames with no detection are stored as NaN with visibility 0, plus a per-frame `detected` flag.
> NOTE: Pose inference time per frame is recorded during extraction (pose model only, not end-to-end).
> NOTE: Output: one `.npz` per video under `data/skeletons/<estimator>_<variant>/<dataset>/`, with the same video id across estimators so they can be compared file by file.
> NOTE (17 Dec 2026): RTMPose added via rtmlib 0.0.16 (ONNX Runtime, CPU). Top-down, two steps per frame: a YOLOX person detector, then RTMPose on the person found. Variant `balanced` by default = YOLOX-m (640×640) + RTMPose-m (256×192, body7); `lightweight` = YOLOX-tiny + RTMPose-s; `performance` = YOLOX-x + RTMPose-x (384×288). Output: 17 joints, COCO order, which contains all 13 joints we keep.
> NOTE (17 Dec 2026): the detector and pose model are called separately rather than through rtmlib's `Body()`, because `Body()` runs RTMPose on the whole image when no person is detected and so never reports a missed frame. Here, no box means NaN, as with MediaPipe. When several people are detected, the largest box is kept (all datasets have one subject); the count is stored per frame (`people`).
> NOTE (17 Dec 2026): RTMPose's per-joint score is a SimCC peak value, not a probability, and is not on the same scale as MediaPipe's visibility (0 to 1). Any confidence threshold in preprocessing must be chosen per estimator. Timing for RTMPose covers detector + pose model together.
> NOTE (17 Dec 2026): MediaPipe output checked unchanged after the refactor: URFD fall-01 re-extracted, identical detections and keypoints (max difference 0.0).
> NOTE (17 Dec 2026, first RTMPose run, URFD fall-01, 160 frames): person found in 81% (RTMPose balanced) vs 78% (MediaPipe lite). Both 116, RTMPose only 14, MediaPipe only 9, neither 21. RTMPose misses frames 112-158 (person lying on the floor after the fall). Never more than one person detected. Scores 0.08-1.06 (confirms not 0 to 1). Timings from this run are NOT valid: laptop was on battery at 800 MHz (rule: plugged in, nothing else running).
> NOTE (17 Dec 2026, overlay checked by eye, Kingsley): where RTMPose finds the person during the fall, the joints sit on the right body parts and follow the body. Missing frames: RTMPose 112-117, 127-128, 130, 138-158 (30); MediaPipe 121-143, 145, 147-157 (35). Both lose the person once they are lying on the floor, so this is not specific to one estimator. Gaps longer than 5 frames are not filled (3.5), so the "no person found" rule decides those windows.

## 3.5 Preprocessing

> NOTE: Planned (not yet implemented): person/joint selection, gap filling (≤5 frames, linear, with mask), hip-centred torso-scaled normalisation with minimum L clamp, sliding windows (W ≈ 1 s, stride S), majority-rule labels. Hip speed is computed before centring. No per-video min-max scaling.
> NOTE (superseded 9 Dec 2026 by `docs/protocol.md`): resample to 15 fps first; windows are **2 s** with a **0.5 s** stride (not ≈1 s); the majority rule is replaced by the half-of-the-fall rule with an ambiguous band. Window count formula still holds, in resampled frames.
> NOTE: Window count = ⌊(N − W)/S⌋ + 1.
> NOTE (15 Dec 2026, `docs/protocol.md` §3): stride is now **0.4 s = 6 frames** at 15 fps, not 0.5 s (0.5 s is 7.5 frames, not a whole number). Neighbouring windows overlap by 1.6 s; a new decision 2.5 times a second. Worked example: a 60 s trial gives N = 900, W = 30, S = 6, so ⌊(900 − 30)/6⌋ + 1 = **146 windows**. Cost: about 25% more windows than a 0.5 s stride.

## 3.6 Classifiers

> NOTE: A, B, C ladder. Fill in as each is built.

## 3.7 Evaluation Protocol

> NOTE: Summarise `docs/protocol.md` once it's written (before any training). Subject-wise 5-fold on UP-Fall, cross-dataset tests without retraining.
> NOTE (protocol drafted 9 Dec 2026, `docs/protocol.md`): resample to 15 fps from real timestamps; 2 s windows, 0.5 s stride; window = fall if fall frames ≥ ½ × min(window, fall length), not fall if none, otherwise ambiguous (left out of training and window scores, kept for event scores); 4-fold pilot on S1-4, 5-fold main on all 17 subjects (`configs/splits.json`); threshold = best F2 on validation subjects; window-level and event-level measures (falls detected, false alarms per hour, delay to alarm).
> NOTE (15 Dec 2026): stride in the line above is now **0.4 s** (6 frames), changed during protocol review before any training and recorded in the protocol change log. Worth one sentence in 3.7: rule changes are dated and logged, and made before test results are seen.
> NOTE: URFD marks every fall as exactly 1.00 s (30 frames of label 0, all 30 fall clips, checked 9 Dec 2026) while UP-Fall S1A1T1's falling period is ~2.8 s. The datasets define "the fall" differently, which is why the window label rule uses half of the fall rather than half of the window. Worth one sentence in 3.7.
> NOTE: URFD daily-activity clips contain 819 label-0 frames ("temporarily low", e.g. sitting or lying down). They are treated as not fall.

## 3.8 Metrics

> NOTE: Sensitivity, specificity, precision, G-mean, F1, F2, false alarms per hour. Give formulas.

## 3.9 Edge Benchmarking

> NOTE: End-to-end FPS, latency, peak memory, with pose extraction included.
> NOTE: Device confirmed 9 Dec 2026: the department's Pi is a **Raspberry Pi 4** (not a Pi 5). Devices: laptop, NVIDIA Jetson Orin Nano, Raspberry Pi 4. Still to record: Pi 4 RAM (1/2/4/8 GB), OS (must be 64-bit), cooling; laptop CPU and RAM.
> NOTE: Order of work (supervisor, 9 Dec 2026): timing on the devices is done with the handcrafted model and both pose estimators *before* the deep models are trained; the deep models are then timed with the same script. Worth one sentence in 3.9 so the reader knows all classifiers were timed the same way.
> NOTE: Edge hardware approved by supervisor (24 Nov 2026): Raspberry Pi **and** NVIDIA Jetson. Record exact models (e.g. Pi 4/5, RAM; Jetson Nano/Orin), OS and power mode. Two devices = CPU-only edge vs GPU edge, a useful contrast.
