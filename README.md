# Edge-Deployable Skeleton-Based Human Fall Detection

Final year project, Department of Systems Engineering, University of Lagos.

- **Author:** Kingsley Ihemelandu (Matric No: 210407040)
- **Supervisor:** Dr. Micheal Ogundero

## What this project does

A pretrained pose estimator turns each video frame into a skeleton (joint positions). A fall classifier built in this project reads a short window of skeletons and decides fall or not fall. The project compares three classifier types on the same skeleton data, tests them on people the models have never seen, and measures end-to-end speed on edge computing hardware, with pose extraction included.

**Aim:** to develop and evaluate a skeleton-based system that detects human falls from video, to determine which of three classifier types (handcrafted features, recurrent network, graph-convolutional network) gives the best balance of detection performance on unseen subjects and processing speed on edge computing hardware, and to measure how much that performance drops under staged ward-like conditions.

## Status

- [x] Environment set up
- [x] One video processed with MediaPipe, skeleton overlay saved (URFD pilot, 4 clips, checked by eye)
- [ ] Datasets downloaded and file counts checked
- [x] Skeleton extraction script
- [ ] Preprocessing code
- [ ] Evaluation protocol written
- [ ] Baseline A: handcrafted features + tree model
- [ ] Model B: LSTM or GRU
- [ ] Model C: lightweight ST-GCN
- [ ] Edge benchmark

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -c "import mediapipe, cv2; print('ok')"
```

Run scripts with `uv run python <script>` so they use this environment.

## Folder layout

```
src/fall/        code: extract, preprocess, features, models, evaluate, benchmark
configs/         settings: window length, thresholds, subject split lists
notebooks/       quick experiments and plots
experiments/     one log entry per run: date, settings, split, result
docs/            evaluation protocol, notes, figures
data/            datasets and skeleton files (not committed, see below)
```

## Data

Data is not stored in git. `data/` is in `.gitignore`.

```
data/
  raw/
    upfall/  urfd/  le2i/  ward_like/
  skeletons/
    <estimator>_<variant>/        e.g. mediapipe_lite, mediapipe_full, alphapose
      <dataset>/
        <video_id>.npz
```

The same video keeps the same `<video_id>` in every estimator folder, so results from different pose estimators can be compared file by file. Each `.npz` file holds:

- `keypoints`: array of shape (frames, joints, 3) with x, y and confidence
- `fps`, `width`, `height`
- `joint_names`
- `estimator`, `variant`, `version`
- `source_video`: path of the video it came from

### Datasets

| Dataset | Role | Where |
| --- | --- | --- |
| UP-Fall | Train, validate, test | HAR-UP project site: http://sites.google.com/up.edu.mx/har-up/ |
| URFD | Test only | https://fenix.ur.edu.pl/mkepski/ds/uf.html (CC BY-NC-SA 4.0, non-commercial academic use) |
| Le2i | Test only | Original host not confirmed. Kaggle mirror: https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia (check contents and licence) |
| Ward-like set | Test only | Self-recorded, with consent. Not committed. |

Check the licence and citation terms of each dataset before use. No real patient data is used.

## Pipeline

1. **Extract:** video to skeleton files, once per video and estimator.
2. **Preprocess:** select person and joints, fill short gaps, normalise (hip-centred, torso-scaled), cut windows, label windows.
3. **Classify:** handcrafted features + tree model, recurrent network, graph-convolutional network.
4. **Evaluate:** subject-wise splits; sensitivity, specificity, G-mean, F2, false alarms per hour.
5. **Benchmark:** end-to-end frames per second, latency and peak memory, pose extraction included.

## Evaluation rules

- Splits are by subject, never by clip or window.
- Windows from one video stay in one split.
- Settings are chosen on training and validation subjects only.
- The same preprocessing is used for every dataset, estimator and classifier.
- Every experiment is logged in `experiments/`.

## Documents

- Project proposal and working document: kept outside this repository.
- Evaluation protocol: `docs/protocol.md` (to be written before any training).

## References

- Hoang et al. (2023). Advances in Skeleton-Based Fall Detection in RGB Videos: From Handcrafted to Deep Learning Approaches. IEEE Access, 11, 92322 to 92352.
- Inturi et al. (2023). Synergistic Integration of Skeletal Kinematic Features for Vision-Based Fall Detection. Sensors.
- Raza et al. (2023). Human Fall Detection from Sequences of Skeleton Features using Vision Transformer. VISAPP 2023.
- Raza et al. (2025). Human fall detection using pose estimation: From traditional machine learning to vision transformers. Engineering Applications of Artificial Intelligence, 143, 109809.
- Yan, Xiong and Lin (2018). Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI 2018.
