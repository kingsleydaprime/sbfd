# Chapter 4: Results and Discussion

## 4.1 Pilot: Pose Estimator Detection Rate

> NOTE: First real measurement, MediaPipe lite, on 10 Nov 2026 (log it in `experiments/` too):
>
> | Video | Frames | Person found | ms/frame |
> |---|---|---|---|
> | URFD fall-01-cam0 | 160 | 36% | 56.0 |
> | URFD adl-01-cam0 | 150 | 61% | 40.8 |
>
> NOTE: Missing-frame ranges (overlay.py, 10 Nov 2026). URFD cam0 runs at about 30 fps (160 frames ≈ 5.3 s).
> - fall-01: missing 0–7, 12–53, 55–57, 59, 64–78, 99, 120, 127–146, 148–159. Detected mostly 79–126 (2.6–4.2 s). Last 1.1 s almost all missing.
> - adl-01: missing 0–57 (first 1.9 s) only, then detected continuously to the end.
> NOTE: The fall/ADL difference is **not** only lying-down failure: both clips lose roughly the first 1.9 s. A plain "% of all frames" counts "nobody in frame" the same as "person there but missed". Detection rate should be measured over frames where a person is actually present. Visual check pending.
> NOTE: adl-01 checked by eye (Kingsley, 10 Nov 2026): the room is empty at the start, then a man walks in and bends. So frames 0–57 are correct "no person" outputs. Frames 58–149 are all flagged "detected" (92/92), **but whether those skeletons sit on the man is not yet checked**. See the next note.
> NOTE: **Root cause found (fall-01, 11 Nov 2026):** the URFD `.mp4` is a side-by-side composite, with the depth image on the left and RGB on the right. MediaPipe was given the whole composite. The man is in the room from frame 0 but is missed, and at frame 62 the "detected" skeleton is drawn on an office chair, not the man (screenshot saved as `figures/urfd-composite-chair-false-detection.png`). Two consequences:
> 1. The 36% / 61% figures measure nothing useful. The input was wrong, not (only) the pose estimator.
> 2. `detected = True` does not mean the skeleton is correct. A false detection on furniture is worse than a miss, because the classifier would read chair motion as body motion.
> NOTE: Methodology lesson for the report: inspect one raw input frame per dataset *before* extraction. A pilot check like this is worth reporting because it shows the pipeline was validated, not assumed.
> NOTE: Cause **not yet known**. Next: overlay videos, then the full/heavy variants. Don't conclude anything from two clips.
> NOTE: This matters for the report whatever the cause. If the pose estimator loses people once they're on the floor, the best classifier can't recover, and that's a finding about the whole pipeline.
> NOTE: **Rerun on correct input (25 Nov 2026):** URFD RGB PNG frames (`*-cam0-rgb`), MediaPipe lite, `--fps 30`, laptop CPU. Pose time only, not end-to-end.
>
> | Clip | Frames | Person found | ms/frame | Composite run (wrong input) |
> |---|---|---|---|---|
> | adl-01 | 150 | 91% | 16.1 | 61% |
> | adl-02 | 180 | 77% | 15.7 | not run |
> | fall-01 | 160 | 78% | 16.6 | 36% |
> | fall-02 | 110 | 100% | 16.1 | not run |
>
> Detection rose sharply once the depth half was removed. **Not yet checked by eye.** Watch for: adl-01 earlier looked like an empty room for frames 0–57 (judged from the composite), yet only ~13 frames are now missed, so either the man is visible earlier than thought, or some of those are false detections. Overlays decide.
> NOTE: **fall-01 missed frames vs URFD labels (25 Nov 2026).** Labels (`urfall-cam0-falls.csv`, 1-based): standing frames 1–82, falling 83–112, lying 113–160. Overlay (0-based) shows no detection at 121–143, 145, 147–157 (35 frames, 4.0–5.3 s). So **almost all misses are while lying on the floor**; standing and falling frames are detected. Supports the "pose estimator loses people on the floor" concern with MediaPipe lite. Next: visual check that detected frames sit on the man; then compare full/heavy variants. Only one clip, so not a conclusion yet.
> NOTE: **Correction after visual check (Kingsley, 25 Nov 2026):** fall-01 overlay: skeleton sits on the man in every detected frame, including just after landing (113–120). Detection stops when his **head and upper body leave the camera frame**, not because he is lying down. So the misses are an **out-of-frame** effect (camera placement), not a lying-pose failure of MediaPipe. The earlier reading from numbers alone was wrong: another case for visual checks.
> NOTE: Consequences: (1) for the report, distinguish "person out of frame" from "person in frame but missed" when describing detection rate; (2) for preprocessing, a gap of ~23 frames after a fall is far longer than the planned ≤5-frame gap fill, so long gaps need their own handling (e.g. mask, or treat disappearance after rapid descent as information); (3) for the ward-like recordings, place the camera so the floor area beside the bed is fully in view.
> NOTE: **adl-01 visual check (Kingsley, 25 Nov 2026):** missed frames 0–13 only (0–0.5 s), when the room is empty, so these are correct "no person" outputs. From frame 14 on, the skeleton is on the man in every frame; no false detections. On the composite input he was missed until frame 57, so ~43 frames of real misses were caused by the bad input. adl-01 extraction: **OK**.
> NOTE: **adl-02 visual check (Kingsley, 25 Nov 2026):** missed frames 0–40 only (0–1.4 s), room empty, so correct "no person" outputs. Skeleton on the person in every detected frame, no false detections. The 77% is low only because of the empty start. adl-02 extraction: **OK**.
> NOTE: **fall-02 visual check (Kingsley, 25 Nov 2026):** fall from a chair; person detected in all 110 frames, skeleton on him throughout, including after landing. fall-02 extraction: **OK**.
> NOTE: **URFD pilot summary (25 Nov 2026), MediaPipe lite on RGB frames:** all 4 clips checked by eye. No false detections. Every missed frame was either an empty room (adl-01, adl-02) or the person partly out of the camera view (fall-01). No case of a person in plain view being missed. Pose time ≈ 16 ms/frame on the laptop CPU. Pipeline validated on correct input; ready to extract UP-Fall. Small sample (4 clips): a check of the pipeline, not a measure of MediaPipe's accuracy.
> NOTE: **First UP-Fall trial (25 Nov 2026):** Subject1 Activity1 Trial1 Camera1, MediaPipe lite, `--fps 19.6`: 195 frames, person found in 100%. **Visual check (Kingsley, 25 Nov 2026):** skeleton on the subject throughout, including lying at the end. A second person walks into view and the skeleton does **not** jump to him. Extraction: **OK**.
> NOTE: With `num_poses=1`, MediaPipe follows one person. It held the right one here, but this matters for the ward-like set (two people in frame by design): check there whether it ever switches to the other person.
> NOTE: Timing puzzle: **41.9 ms/frame median** on UP-Fall vs **15.4 ms** on URFD fall-01, same picture size (640×480), same laptop, same model. So the difference is probably the laptop's state (power mode, battery, other programs), not the data. To test: rerun URFD fall-01 now and compare.
> NOTE: **Timing test result (25 Nov 2026):** URFD fall-01 rerun, same settings: **33.5 ms/frame** (was 16.6 ms on the first run). Laptop at the time: on **battery** (discharging) with a system load average of ~3.4. The slowdown is mainly the laptop's state, not UP-Fall's data. All timings so far are informal; real speed measurements (Ch. 3.9) must be taken plugged in, with a fixed power mode and no other heavy programs, and the conditions recorded. Lesson for Ch. 3.9: timings only count when taken under fixed, recorded conditions (plugged in, same power mode, nothing else running).

## 4.2 Classifier Results on UP-Fall (Subject-Wise)

## 4.3 Cross-Dataset Results (URFD, Le2i)

## 4.4 Ward-Like Set

> NOTE: Ward-like set dropped from the objectives (supervisor, 2 Dec 2026). Replace this section with the live volunteer demonstration (a demonstration, not a measurement), or remove it.

## 4.5 Failure Analysis (Sitting, Bending, Lying Down)

## 4.6 Edge Benchmark

## 4.7 Discussion
