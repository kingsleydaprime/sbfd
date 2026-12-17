# Edge-Deployable Skeleton-Based Human Fall Detection

Final year project, Department of Systems Engineering, University of Lagos.

- **Author:** Kingsley Ihemelandu (Matric No: 210407040)
- **Supervisor:** Dr. Micheal Ogundero

## What this project does

A pretrained pose estimator turns each video frame into a skeleton (joint positions). A fall classifier built in this project reads a short window of skeletons and decides fall or not fall. The project compares handcrafted and deep learning classifiers on the same skeleton data, tests them on people the models have never seen, and measures end-to-end speed on edge computing hardware, with pose extraction included.

**Aim:** to develop and evaluate a classifier (handcrafted and deep learning) for a skeleton-based human fall detection system that gives the optimal balance of detection performance on unseen subjects and processing speed on edge computing hardware.

**Objectives:**

1. To process fall videos from public datasets into skeleton sequences, which record the positions of the body's joints over time, for use in developing a classifier.
2. To identify the key features in the skeleton data that separate a fall from normal movement.
3. To develop fall detection classifiers: one that learns from the selected features (handcrafted features with a tree-based model) and others that learn directly from the skeleton data (deep learning).
4. To evaluate and validate the classifiers developed in objective 3 on unseen subjects, and to measure their processing speed on edge computing hardware.

Alarm and notification systems are out of scope. No real patient data is used.

## Status

Done so far:

- [x] Environment set up (`uv`, Python 3.14)
- [x] Skeleton extraction script with MediaPipe BlazePose (`src/sbfd/extract.py`) and an overlay checker (`src/sbfd/overlay.py`)
- [x] URFD pilot (10 falls, 10 normal activities) and first UP-Fall trial extracted and checked by eye
- [x] Demo classifier for the 2 December 2026 presentation (`src/sbfd/demo.py`, results in `experiments/2026-12-02-demo/`). A quick proof that the pipeline works, not the final method.

Order of work agreed with the supervisor:

1. [ ] Download UP-Fall Subjects 1 to 4 and test on people the model has never seen (handcrafted features + tree model)
2. [~] Write the evaluation protocol (drafted, under review): window length, labelling rule, measures (`docs/protocol.md`)
3. [~] Add RTMPose as the second, more accurate pose estimator (`--estimator rtmpose`; written, first run pending)
4. [ ] Time the full pipeline on the laptop, an NVIDIA Jetson Orin Nano and a Raspberry Pi 4
5. [ ] Train the two deep models on the same windows: a recurrent network and ST-GCN
6. [ ] Try the system live on a volunteer as a demonstration (with written consent)

Step 2 is written before any model is trained or tested, so the rules cannot be bent to fit the results. Once the deep models exist (step 5), they are timed on the same devices with the same benchmark script.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -c "import mediapipe, cv2; print('ok')"
```

Run everything from the project root with `uv run`, so it uses this environment.

## Usage

```bash
# Extract skeletons from one video, or from every video in a folder
uv run python -m sbfd.extract --input data/raw/urfd --dataset urfd

# Folders of image frames, one folder per sequence (UP-Fall style)
uv run python -m sbfd.extract --input data/raw/upfall --dataset upfall --images --fps 18

# Same, with RTMPose (writes to data/skeletons/rtmpose_balanced/)
uv run python -m sbfd.extract --input data/raw/upfall --dataset upfall --images --fps 18 --estimator rtmpose

# Draw the extracted skeleton over the video, to check it by eye
uv run python -m sbfd.overlay --npz data/skeletons/mediapipe_lite/urfd/fall-01-cam0-rgb.npz

# Presentation demo classifier (writes to experiments/2026-12-02-demo/)
uv run python -m sbfd.demo
```

`extract` options: `--estimator mediapipe|rtmpose` (default `mediapipe`), `--variant` (MediaPipe: `lite` (default), `full`, `heavy`; RTMPose: `lightweight`, `balanced` (default), `performance`), `--device cpu|cuda` (RTMPose only), `--limit N` to try only the first N sequences, `--overwrite` to redo files that already exist.

## Folder layout

```
src/sbfd/        code: extract, overlay, demo, and (to come) preprocess, features, models, evaluate, benchmark
configs/         settings: window length, thresholds, subject split lists
notebooks/       quick experiments and plots
experiments/     one log entry per run: date, settings, split, result
docs/report/     final year report, one markdown file per chapter
data/            datasets and skeleton files (not committed, see below)
weights/         downloaded pose estimator models (not committed)
```

## Data

Data is not stored in git. `data/` and `weights/` are in `.gitignore`.

```
data/
  raw/
    upfall/  urfd/  le2i/
  skeletons/
    <estimator>_<variant>/        e.g. mediapipe_lite, mediapipe_full, rtmpose
      <dataset>/
        <video_id>.npz
```

The same video keeps the same `<video_id>` in every estimator folder, so results from different pose estimators can be compared file by file. Each `.npz` file holds:

- `keypoints`: array of shape (frames, joints, 3) with x, y and confidence
- `detected`: per frame, whether a person was found
- `people`: per frame, how many people the estimator found (one is kept)
- `ms_per_frame`: estimator time per frame (RTMPose: detector + pose model)
- `confidence`: what the third keypoint value means (MediaPipe visibility 0 to 1; RTMPose score, not 0 to 1)
- `fps`, `width`, `height`
- `joint_names`
- `estimator`, `variant`, `version`
- `source_video`: path of the video it came from

All joints the estimator gives are saved: 33 for MediaPipe, 17 (COCO order) for RTMPose. The 13 used by the classifiers (nose, shoulders, elbows, wrists, hips, knees, ankles) are selected later, during preprocessing.

### Datasets

| Dataset | Role | Where |
| --- | --- | --- |
| UP-Fall | Train, validate, test | HAR-UP project site: http://sites.google.com/up.edu.mx/har-up/ |
| URFD | Test only | https://fenix.ur.edu.pl/mkepski/ds/uf.html (CC BY-NC-SA 4.0, non-commercial academic use). The `*-cam0-rgb.zip` frames are used, not the side-by-side `.mp4` files. |
| Le2i | Test only | Original host not confirmed. Kaggle mirror: https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia (check contents and licence) |

Check the licence and citation terms of each dataset before use.

## Pipeline

1. **Extract:** video to skeleton files, once per video and pose estimator (MediaPipe BlazePose, lightweight; RTMPose, more accurate).
2. **Preprocess:** select person and joints, fill short gaps, normalise (hip-centred, torso-scaled), cut windows, label windows.
3. **Classify:** handcrafted features + tree model, recurrent network (LSTM or GRU), lightweight ST-GCN.
4. **Evaluate:** subject-wise splits; sensitivity, specificity, G-mean, F2, false alarms per hour.
5. **Benchmark:** end-to-end frames per second, latency and peak memory, pose extraction included, on a laptop, a Jetson Orin Nano and a Raspberry Pi 4.

## Evaluation rules

- Splits are by subject, never by clip or window.
- Windows from one video stay in one split.
- Settings are chosen on training and validation subjects only.
- The same preprocessing is used for every dataset, estimator and classifier.
- Every experiment is logged in `experiments/`.

## Documents

- Report: `docs/report/` (Introduction, Literature Review, Methodology, Results and Discussion, Conclusion, references).
- Evaluation protocol: `docs/protocol.md` (window length, labelling rule, subject splits, measures). Subject lists in `configs/splits.json`.

## References

- Hoang et al. (2023). Advances in Skeleton-Based Fall Detection in RGB Videos: From Handcrafted to Deep Learning Approaches. IEEE Access, 11, 92322 to 92352.
- Inturi et al. (2023). Synergistic Integration of Skeletal Kinematic Features for Vision-Based Fall Detection. Sensors.
- Raza et al. (2023). Human Fall Detection from Sequences of Skeleton Features using Vision Transformer. VISAPP 2023.
- Raza et al. (2025). Human fall detection using pose estimation: From traditional machine learning to vision transformers. Engineering Applications of Artificial Intelligence, 143, 109809.
- Yan, Xiong and Lin (2018). Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI 2018.
