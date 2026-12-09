# 2026-12-02: presentation demo classifier

**What ran:** `uv run python -m sbfd.demo` (src/sbfd/demo.py). Quick proof that the pipeline works, not the final method.

**Data:** 21 sequences. URFD fall-01..10 and adl-01..10 (cam0 RGB frames, 30 fps), plus UP-Fall S1A1T1 Camera1 (19.6 fps).
Skeletons: MediaPipe BlazePose lite (`data/skeletons/mediapipe_lite/`). URFD 03-10 downloaded and extracted on this date.

**Settings:** 13 joints; gaps filled by linear interpolation; coordinates divided by the sequence's median torso length;
1 s windows, 0.25 s stride; window = fall if at least half its frames are "falling" (URFD label 0, UP-Fall tags 1-5);
12 handcrafted features; random forest (200 trees, balanced class weights, random_state 0);
leave-one-sequence-out (each sequence tested by a model trained on the other 20).

**Results:** see `results.txt` and `fall_probability.png`.
- 10 of 11 fall sequences detected (fall-03 missed, peak just under 0.5).
- 4 of 10 normal sequences gave a false alarm (adl-01, 02, 05, 10).
- Per window: sensitivity 68.0% (34/50), specificity 94.0% (312/332).
- Pose 34.1 ms/frame mean (measured while downloads were running, so not a clean speed number); classifier ~1.8 ms/window.

**Caveats:** tiny data, mostly one dataset, splits by sequence not by subject (URFD has few people, so the same
person can appear in training and test), threshold not tuned, MediaPipe lite only.
