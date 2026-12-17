# Evaluation protocol

Written 9 December 2026, **before any model is trained or tested under it.**
Status: **draft, waiting for Kingsley's review.** Once reviewed, it is frozen. Any later change goes in the
change log at the bottom, with the date and the reason.

These rules apply in the same way to every classifier (tree model, recurrent network, ST-GCN), every pose
estimator (MediaPipe BlazePose, RTMPose) and every dataset (UP-Fall, URFD, Le2i).

## Summary

| Rule | Choice |
| --- | --- |
| Time base | Every sequence resampled to **15 frames per second** using its real timestamps |
| Window | **2 s** (30 frames at 15 fps) |
| Stride | **0.4 s** (6 frames at 15 fps; a new decision 2.5 times a second) |
| Fall frames | UP-Fall tags 1-5; URFD label 0 in fall clips only; Le2i annotated fall frames |
| Window label | **Fall** if it holds at least half of the fall, or is at least half fall. **Not fall** if it holds no fall frames. Anything in between is **ambiguous** |
| Split | By subject only. 5 folds on all 17 UP-Fall subjects; a 4-fold pilot on Subjects 1-4 first |
| Threshold | Chosen on validation subjects only, to give the highest F2 |
| Main measures | Window level: sensitivity, specificity, precision, G-mean, F1, F2. Event level: falls detected, false alarms per hour, delay to alarm |
| Other datasets | URFD and Le2i used for testing only, with no retraining and no change of threshold |

## 1. Time base: resample to 15 fps

The datasets have different frame rates: UP-Fall about 18-20 fps, and not steady (S1A1T1 measured 19.6 fps,
with gaps of 46-52 ms); URFD 30 fps; Le2i to be measured. A window of "30 frames" would then cover 1.5 s in one
dataset and 1 s in another. So every skeleton sequence is first resampled onto an even 15 fps grid, using
each frame's real timestamp (UP-Fall file names, URFD `*-data.csv`), by straight-line interpolation between
neighbouring frames. All windows, speeds and accelerations are computed on this grid.

**Why 15 fps:** it is below the frame rate of every dataset, so no dataset has to be stretched with
made-up frames. A fall's fast part lasts about a second, which still gives about 15 points. A lower rate is
also kinder to the Raspberry Pi 4.

## 2. Window length: 2 s

The classifier decides from a 2 s slice of skeletons.

**Why:** in UP-Fall S1A1T1 the falling period lasts about 2.8 s, and in URFD it is marked as 1 s. A 2 s window
can hold the fast drop and the moment the person lands. A 1 s window often sees only part of the drop. A 3 s
window delays the alarm and more often mixes two activities.

## 3. Stride: 0.4 s

A new window starts every 0.4 s (6 frames at 15 fps), so the system makes a decision 2.5 times a second.
Neighbouring windows overlap by 1.6 s.

**Number of windows** in a sequence of *N* frames, with window length *W* and stride *S* (both in frames):

  windows = ⌊(*N* − *W*) / *S*⌋ + 1

Example: a 60 s trial at 15 fps has *N* = 900, so ⌊(900 − 30) / 6⌋ + 1 = **146 windows**.

**Why 0.4 s:** it is a whole number of frames at 15 fps (0.5 s would be 7.5 frames, and a window cannot start
halfway through a frame). It keeps the delay to the next decision short without producing many
near-identical windows, which would mostly repeat the same information and slow training. The cost is about
25% more windows than a 0.5 s stride.

## 4. Which frames count as falling

| Dataset | Fall frames | Everything else |
| --- | --- | --- |
| UP-Fall | `Tag` 1-5 (falling forward using hands, falling forward using knees, falling backwards, falling sideward, falling sitting in empty chair) | `Tag` 6-11 (walking, standing, sitting, picking up an object, jumping, laying) |
| URFD | Label 0 ("falling") in **fall clips** | Labels −1 and 1. In daily-activity clips **all** frames are not fall, including their label 0 frames, which mark a person temporarily low (sitting down, lying down), not a fall |
| Le2i | Frames between the annotated fall start and fall end | All other frames. **To check after download:** that each video's annotation file gives these two frame numbers |

Lying on the floor *after* a fall (UP-Fall tag 11, URFD label 1) is **not fall** at the frame level. The
classifier must learn the fall itself, not "someone is lying down", because lying down on purpose (UP-Fall
activity 11) is a normal activity.

The tag list must be checked against Table 5 of the UP-Fall paper (Martínez-Villaseñor et al., 2019) before
the first training run.

## 5. How a window gets its label

Let *f* be the number of fall frames inside the window, *W* the window length in frames (30), and *L* the
length in frames of the fall the window overlaps.

- **Fall** if *f* ≥ ½ × min(*W*, *L*). In words: the window holds at least half of the fall, or the window is
  at least half fall.
- **Not fall** if *f* = 0.
- **Ambiguous** otherwise (the window just touches the edge of a fall).

**Why this rule and not "at least half the window":** URFD marks every fall as exactly 1.00 s (checked on all
30 fall clips, 9 Dec 2026). With 2 s windows, "half the window" would need all of that 1 s in one window, so
almost no URFD window would be a fall. "Half of the fall" works for a 1 s fall and a 2.8 s fall alike.

**Ambiguous windows** are left out of training and out of the window-level scores, because their true answer
is unclear. They are **kept** for the event-level scores (section 8), because a real system sees every window.

**No person found:** if the pose estimator finds no person in more than half of a window's frames, the
window gets no decision. It is left out of training. In the event-level scores it counts as "no alarm".

## 6. Splitting the data: by person, never by clip or window

No person appears in more than one of training, validation and test within a fold. All windows from one
trial stay together.

**Pilot (UP-Fall Subjects 1-4, Camera 1).** Four folds. Each fold tests one subject, validates on the next
one, and trains on the other two. Pilot results show that the code works. They are labelled "pilot" and are
**not** the reported results.

| Fold | Test | Validation | Train |
| --- | --- | --- | --- |
| P1 | 1 | 2 | 3, 4 |
| P2 | 2 | 3 | 1, 4 |
| P3 | 3 | 4 | 1, 2 |
| P4 | 4 | 1 | 2, 3 |

**Main (all 17 UP-Fall subjects, Camera 1).** Five folds. The test subjects are taken in blocks; validation
is the next two subjects after the block.

| Fold | Test | Validation | Train |
| --- | --- | --- | --- |
| 1 | 1, 2, 3, 4 | 5, 6 | 7-17 |
| 2 | 5, 6, 7, 8 | 9, 10 | 1-4, 11-17 |
| 3 | 9, 10, 11 | 12, 13 | 1-8, 14-17 |
| 4 | 12, 13, 14 | 15, 16 | 1-11, 17 |
| 5 | 15, 16, 17 | 1, 2 | 3-14 |

The same lists are in `configs/splits.json`, which the code reads. Every subject is tested exactly once.
Subject 8's missing trials (Activity 11, Trials 2 and 3) are simply absent. Camera 2 is not used for the
main results.

## 7. Choosing settings without looking at the test subjects

- Every setting (features, tree depth, network size, learning rate, number of training rounds, **and the
  decision threshold**) is chosen using the training and validation subjects only.
- **Threshold:** the model gives each window a fall probability. The threshold that gives the highest F2 on
  the validation subjects is used for that fold's test subjects. F2 is chosen because it counts a missed
  fall as worse than a false alarm.
- The test subjects of a fold are scored **once**, after all settings for that fold are fixed. If a result
  makes a change necessary, the change goes in the change log and **every** fold is scored again.
- Models with randomness (random forest, the deep models) use fixed seeds. The deep models are trained with
  three seeds (0, 1, 2), and the spread across seeds is reported too.

## 8. Measures

### Window level

With TP = fall windows called fall, FN = fall windows missed, TN = not-fall windows left alone, FP = not-fall
windows called fall:

| Measure | Formula | Meaning |
| --- | --- | --- |
| Sensitivity (recall) | TP / (TP + FN) | Share of fall windows caught |
| Specificity | TN / (TN + FP) | Share of normal windows left alone |
| Precision | TP / (TP + FP) | Share of "fall" calls that were right |
| G-mean | √(sensitivity × specificity) | One number that drops if either of the two is poor |
| F1 | 2 × precision × recall / (precision + recall) | Balance of precision and recall |
| F2 | 5 × precision × recall / (4 × precision + recall) | Like F1, but recall counts twice as much as precision |

Accuracy is not reported on its own, because most windows are not falls: a model that never says "fall"
would still score high.

### Event level (what an alarm system would do)

- **Alarm:** consecutive windows called "fall" merge into one alarm.
- **Fall detected:** at least one alarm starts between the start of the fall and 2 s (one window) after the
  fall's last frame. Reported as falls detected ÷ falls.
- **False alarms per hour:** alarms in the daily-activity trials (UP-Fall activities 6-11, URFD and Le2i
  daily-activity clips), divided by the hours of those trials.
- **Delay to alarm:** time from the fall's first frame to the end of the first window that raised the alarm.
  Reported as median and range.

### How results are reported

- For each fold, then the mean and standard deviation over the folds.
- A breakdown by UP-Fall activity, showing which falls are missed and which normal activities cause false
  alarms.
- Every run logged in `experiments/` with date, code version (git commit), settings, split and results.

## 9. Testing on other datasets (URFD, Le2i)

- Test only. Models trained on UP-Fall are used unchanged: the same 5 fold models, the same preprocessing,
  and each fold's threshold from its UP-Fall validation subjects.
- No setting is tuned on URFD or Le2i.
- Results are reported as the mean and spread over the 5 fold models.
- URFD and Le2i clips are not split by person, because they are never used for training.
- URFD uses camera 0 RGB frames only (`*-cam0-rgb.zip`), not the side-by-side `.mp4` files.

## 10. What this protocol does not cover

- The 2 December 2026 demo (`experiments/2026-12-02-demo/`). It was run before this protocol, with 1 s
  windows and a split by recording, so its numbers are not compared with results from this protocol.
- The live volunteer test, which is a demonstration, not a measurement.
- Speed measurement, which has its own rules in the edge benchmark (`BUILD-PLAN.md`, step 8).

## Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-09 | First draft | — |
| 2026-12-15 | Stride 0.5 s → 0.4 s (6 frames); window-count formula added | 0.5 s is 7.5 frames at 15 fps, not a whole number. Changed during review, before any training |
