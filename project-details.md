# Edge-Deployable Skeleton-Based Human Fall Detection

**A Comparative Study of Handcrafted and Deep Temporal Classifiers Under Subject-Independent Evaluation**

- **Author:** Kingsley Ihemelandu (Matric No: 210407040)
- **Supervisor:** Dr. Micheal Ogundero
- **Department:** Systems Engineering, University of Lagos
- **Status:** Project proposal, draft of 10 November 2026 (aim and objectives updated 2 December 2026)

## Abstract

Falls are a leading cause of injury in older people, and automatic detection is increasingly needed in hospitals, care homes and private homes. Skeleton-based detection, in which a pretrained pose estimator extracts body joints from video and a classifier decides whether a fall has occurred, is a main camera-based approach and often reports accuracies above 95%. However, published work mostly tests on people seen during training, rarely compares handcrafted and deep classifiers on equal terms, and seldom measures speed on edge hardware. This project builds a skeleton-based fall detection pipeline with two pretrained pose estimators, one accurate and one lightweight, and trains three classifiers of increasing complexity on the same skeleton data: handcrafted features with a tree-based model, a recurrent network and a graph-convolutional network. The classifiers are trained on the public UP-Fall dataset and tested on unseen subjects, on the URFD and Le2i datasets, and on a small set of staged ward-like recordings, using sensitivity, specificity, G-mean, F2 and false-alarm rate. End-to-end speed, latency and memory, with pose extraction included, are measured on edge computing hardware and a personal computer. The planned outcome is an evidence-based recommendation of the simplest classifier that is both accurate and fast enough for deployment, together with a measured account of how performance drops outside clean datasets.

*This abstract describes planned work. No results have been obtained yet.*

**Keywords:** fall detection, human pose estimation, skeleton, edge computing, graph convolutional network, subject-independent evaluation

## 1. Topic

Edge-Deployable Skeleton-Based Human Fall Detection: A Comparative Study of Handcrafted and Deep Temporal Classifiers Under Subject-Independent Evaluation

## 2. Statement of Problem

Falls are the leading cause of injury among older people, and the number of people aged 60 and above is expected to reach 2.1 billion by 2030, so automatic fall detection is increasingly needed in hospitals, care homes and private homes. Camera-based skeleton detection, where a pose estimator extracts body joints and a classifier decides fall or not fall, has become a main approach, with published accuracies often above 95%. However, most studies test on people seen during training, rarely compare simple handcrafted classifiers with deep networks fairly, and seldom measure speed on edge hardware, even though pose estimation alone took about 90% of processing time in one study (Hoang et al., 2023). Therefore, there is a need for a skeleton-based fall detection system that is evaluated on unseen subjects and benchmarked end to end on edge computing hardware, so that the simplest classifier that is both accurate and fast enough can be chosen for real deployment.

## 3. Aim

To develop and evaluate a classifier (handcrafted and deep learning) for a skeleton-based human fall detection system that gives the optimal balance of detection performance on unseen subjects and processing speed on edge computing hardware.

## 4. Objectives

1. To process fall videos from public datasets into skeleton sequences, which record the positions of the body's joints over time, for use in developing a classifier.
2. To identify the key features in the skeleton data that separate a fall from normal movement.
3. To develop fall detection classifiers: one that learns from the selected features (handcrafted features with a tree-based model) and others that learn directly from the skeleton data (deep learning).
4. To evaluate and validate the classifiers developed in objective 3 on unseen subjects, and to measure their processing speed on edge computing hardware.

## 5. Data Collection Procedure

All training will use the public UP-Fall dataset, with URFD and Le2i as unseen test sets. A small self-recorded set of staged ward-like clips is used for testing only, to measure how performance drops outside the clean datasets. No real patient data is used, because that needs hospital ethics approval and patient consent.

| Dataset | Role | Content | Split |
| --- | --- | --- | --- |
| UP-Fall | Main: train, validate, test | 17 subjects aged 18 to 24; 11 activities, 3 trials each = 561 trials per camera; 2 cameras (lateral, frontal), so up to 1,122 clips; 5 fall types, 6 daily activities | By subject: 12 train, 2 validation, 3 test (about 70%, 12%, 18%), rotated across 5 folds |
| URFD | Cross-dataset test only | 70 sequences (30 falls, 40 daily activities); RGB video from the camera parallel to the door | 100% test |
| Le2i | Cross-dataset test only | 191 videos (143 falls, 48 daily activities) in 4 locations: home, office, coffee room, lecture room | 100% test |
| Self-recorded ward-like set | Real-world gap test only | About 30 clips (15 staged falls, 15 daily activities) with bed or chair, blanket, low light, two people in frame | 100% test |

**Why UP-Fall is the main dataset.** It has the most subjects of these datasets, two camera views, and daily activities that resemble falls (sitting, lying, picking up objects), which suits the hard-negative analysis. It is also used by the closest published work (Inturi et al., 2023; Raza et al., 2023, 2025), so results can be compared.

**Splitting rules.**

- Splits are by subject, never by clip or window, so a test person never appears in training.
- Windows from one video stay in one split.
- Five subject-grouped folds are run, each testing 3 to 4 of the 17 subjects, with 2 further subjects held out for validation. Results are reported as the mean and spread across folds.
- Models trained on UP-Fall are tested without retraining on URFD, Le2i and the ward-like set, to measure how they cope with new rooms, cameras, people and conditions.

**Self-recorded ward-like set (test only).** About 30 short clips (15 staged falls and 15 daily activities) from consenting volunteers, recorded with a USB camera in a ward-like setting: a bed or chair, a blanket covering the body, low light, and a second person in the frame. Falls are staged safely on a crash mat or mattress, and recording needs the supervisor's approval and written consent from every volunteer. These clips are never used for training. Because the set is small, results on it are reported as counts (for example, 12 of 15 falls detected) next to percentages, and compared with the same model's results on UP-Fall to show the drop.

**To confirm before use.**

- Access conditions and research-use licences for all three datasets.
- Subject counts for URFD and Le2i, and total footage hours, which are needed for false alarms per hour.
- Class balance at window level after extraction, since falls last seconds while daily activities last much longer.
- Le2i has only 48 daily-activity videos, so its false-alarm estimates will be weak and will be reported with that caution.

## Open items to resolve

These came up after the proposal text above was written. The text is left unchanged until each is checked.

- **UP-Fall format:** the dataset paper describes camera data as zipped PNG frames (640 by 480, about 18 frames per second), not video files. Wherever this document says "clips" or "videos" for UP-Fall, it means these image sequences. The full dataset is large (about 812 GB consolidated), so download a few subjects from one camera first.
- **UP-Fall clip count:** the dataset page says Subject 8, Activity 11, Trials 2 and 3 are missing, so it's 1,118 clips (559 per camera), not 1,122. Correct the table. (Checked 25 Nov 2026.)
- **UP-Fall format (checked 25 Nov 2026):** confirmed as zipped PNG frames named by timestamp, one CSV per trial with per-frame activity tags. One trial measured about 19.6 fps, not 18.
- **Le2i daily-activity count:** the Hoang et al. (2023) survey gives 48, the Alam et al. (2022) review gives 79. Count the files after download and correct the table.
- **Frame-level fall labels:** check whether each dataset provides them. Where it gives only one label per video, the fall period is marked by hand.
- **Licences and citation terms:** URFD is CC BY-NC-SA 4.0 (non-commercial academic use). UP-Fall and Le2i terms are not yet confirmed.
- **Supervisor decisions (updated 24 Nov 2026):** edge hardware approved, both Raspberry Pi and NVIDIA Jetson (exact models and access dates to record). Update 9 Dec 2026: the Pi is a Raspberry Pi 4 (department's device); Jetson Orin Nano. Ward-like recording approved; consent and approval documents still being obtained, so no recording until they are signed. Raw-video baseline: not done, listed as future work.

## References

- Hoang, V.-H. et al. (2023). Advances in Skeleton-Based Fall Detection in RGB Videos: From Handcrafted to Deep Learning Approaches. IEEE Access, 11, 92322 to 92352. DOI 10.1109/ACCESS.2023.3307138.
- Inturi et al. (2023). Synergistic Integration of Skeletal Kinematic Features for Vision-Based Fall Detection. Sensors.
- Raza et al. (2023). Human Fall Detection from Sequences of Skeleton Features using Vision Transformer. VISAPP 2023, 591 to 598. DOI 10.5220/0011678800003417.
- Raza et al. (2025). Human fall detection using pose estimation: From traditional machine learning to vision transformers. Engineering Applications of Artificial Intelligence, 143, 109809. DOI 10.1016/j.engappai.2024.109809.
- Yan, S., Xiong, Y. and Lin, D. (2018). Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI 2018.
