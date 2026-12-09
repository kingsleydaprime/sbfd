# Chapter 2: Literature Review

## 2.1 Introduction

This chapter reviews the work on which the project builds. It begins with fall detection systems and the vision-based approaches within them, then covers human pose estimation, the preprocessing of skeleton data and the temporal classifiers used to recognise falls. It then describes the public datasets and the evaluation measures used in the field, discusses edge computing and processing speed, and summarises the reviewed studies. The chapter ends with the research gap that this project addresses.

## 2.2 Fall Detection Systems

### 2.2.1 Falls and their consequences

The WHO defines a fall as an event in which a person comes to rest inadvertently on the ground, floor or another lower level (WHO, 2026). As described in Chapter One, falls cause a large number of deaths each year, most of them among adults aged 60 years and older, and the older population is growing (WHO, 2025, 2026). Quick detection matters because it shortens the time before help reaches a person who cannot get up or call for it.

### 2.2.2 Sensing approaches

Fall detection systems are usually divided into three groups according to the sensor used (Igual, Medrano and Plaza, 2013). Wearable systems rely on devices such as accelerometers worn on the body. They are small and cheap, but they work only when the person wears and charges them, which cannot be assumed for people who are confused or unwell. Ambient systems place sensors in the environment, for example pressure sensors in floors or beds, and need no action from the person but cover only the areas where they are installed. Vision-based systems analyse camera images. One camera can cover a room and no device is attached to the person, but the image quality depends on lighting and on the person being in view, and continuous video raises privacy concerns. This project is concerned with the vision-based group.

## 2.3 Vision-Based Fall Detection

### 2.3.1 Early approaches

Early vision-based detectors used handcrafted descriptors computed from the moving person. Charfi et al. (2013) compared support vector machine and AdaBoost classifiers on optimised spatio-temporal descriptors for real-time fall detection, and the Le2i dataset used in this project is associated with that work. Depth sensors were also used: Kwolek and Kepski (2014) combined depth maps with a wireless accelerometer on an embedded platform, and their work is the source of the URFD dataset used in this project.

### 2.3.2 Deep learning on raw video

Deep networks can also classify raw video directly. Toh et al. (2024), for example, apply 3D neural networks to vision-based fall detection. Such models learn from appearance as well as motion, but they process every pixel of every frame and are generally heavier to run than a classifier that works on joint coordinates.

### 2.3.3 Skeleton-based detection

Skeleton-based detection separates the task into two steps. A pose estimator converts each frame into a set of joint positions, and a classifier decides from a sequence of these skeletons whether a fall has occurred. Hoang et al. (2023) describe this as a pipeline of data, keypoint extraction, preprocessing, feature extraction, recognition and evaluation, and tabulate about 25 methods. Their survey finds that OpenPose is the most used estimator, that sequence windows range from 10 to 300 frames with no clear rule for choosing the length, and that LSTM and GRU networks, one-dimensional convolutional networks, graph convolutional networks and transformers all appear alongside handcrafted features. Many of the reviewed methods report accuracy above 98%, but there are no standard training and test splits, which makes the figures hard to compare.

The survey also lists the limits of the field. Most studies use two-dimensional keypoints, acted falls and a single person, and the survey names three-dimensional keypoints, multi-person scenes, privacy, explainability and fall prediction as directions for further work (Hoang et al., 2023).

## 2.4 Human Pose Estimation

### 2.4.1 Principles

Human pose estimation locates the joints of a person in an image. Zheng et al. (2023) survey the deep learning methods developed for this task. For images with several people, two strategies are used. Top-down methods first detect each person and then estimate the pose inside each detected region. Bottom-up methods first detect all joints in the image and then group them into individuals. Each estimator outputs the position of every joint, usually with a confidence score. It does not scale the skeleton to the size of the body or fix its position, so these steps are left to the preprocessing stage.

### 2.4.2 Pose estimators used in fall detection

DeepPose (Toshev and Szegedy, 2014) was an early use of deep neural networks to regress joint coordinates directly. It predicts the coordinates of a single person from an image and refines them with a cascade of regressors. It is a foundational method and is cited here as background.

OpenPose (Cao et al., 2021) is a bottom-up system that detects the poses of several people in real time using part affinity fields to associate body parts with individuals. It is the estimator most often used in the fall detection studies reviewed by Hoang et al. (2023).

AlphaPose (Fang et al., 2023) is a regional multi-person estimator that detects people and estimates the pose inside each detected region, and it also tracks people across frames. In the survey by Hoang et al. (2023), a study by Juraev et al. found that AlphaPose gave the best accuracy for fall detection among the estimators compared. It is heavier than estimators built for mobile devices.

BlazePose (Bazarevsky et al., 2020) was designed for on-device real-time use and outputs 33 body keypoints per person. Its authors report that the network runs at over 30 frames per second on a Pixel 2 phone. Hoang et al. (2023) cite a speed of about 18 frames per second for MediaPipe on a phone CPU. The two figures come from different devices and software versions, which shows how much the reported speed depends on the setting. MediaPipe provides BlazePose in several model sizes, from a lightweight to a heavy version. MoveNet, which is also listed by Hoang et al. (2023), is another lightweight option.

RTMPose (Jiang et al., 2023) is a top-down estimator built for real-time use. It first detects each person and then estimates 17 keypoints inside each detected region. Its authors report 75.8% average precision on the COCO benchmark for the medium model, at over 90 frames per second on an Intel i7-11700 CPU and over 430 on an NVIDIA GTX 1660 Ti GPU. The small model reaches 72.2% at over 70 frames per second on a Snapdragon 865 mobile chip. These figures do not state whether the time for detecting the person is included, so the speed of the full pipeline still has to be measured.

> NOTE: The "about 18 frames per second for MediaPipe" figure from Hoang et al. (2023) is **unverified**. Find the page and record it here.

**Table 2.1: Pose estimators relevant to fall detection**

| Estimator | Method | Reference | Role in this project |
| --- | --- | --- | --- |
| DeepPose | Cascade of deep regressors, single person | Toshev and Szegedy (2014) | Background only |
| OpenPose | Bottom-up, part affinity fields, several people | Cao et al. (2021) | Not used |
| AlphaPose | Regional multi-person estimation with tracking | Fang et al. (2023) | Not used (built for NVIDIA GPUs) |
| RTMPose | Top-down, real-time, 17 keypoints | Jiang et al. (2023) | Accurate candidate |
| BlazePose | Lightweight, on-device, 33 keypoints | Bazarevsky et al. (2020) | Lightweight candidate |
| MoveNet | Lightweight estimator | Hoang et al. (2023) | Not used |

### 2.4.3 Choice of estimators for this project

The project uses one accurate and one lightweight estimator, so that the effect of the estimator on both detection performance and speed can be measured. RTMPose is the accurate candidate, because it reports high accuracy on COCO while still running in real time on an ordinary processor. AlphaPose, which gave the best accuracy in the comparison cited by Hoang et al. (2023), is not used. It is built for NVIDIA GPUs and is heavy, while the speed of this system is compared on a laptop, a Jetson Orin Nano and a Raspberry Pi 5, and only the Jetson has an NVIDIA GPU. MediaPipe BlazePose is the lightweight candidate, because it is designed for fast inference on ordinary processors. Both are used as released, with their weights fixed.

> NOTE (9 Dec 2026): the Pi is a **Raspberry Pi 4**, not a Pi 5 (the department's device). Update "Raspberry Pi 5" in the paragraph above.

> NOTE (decided 2026-12-02): `rtmlib` with `onnxruntime` 1.32.0 installs on Python 3.14. RTMPose figures are from the arXiv abstract (2303.07399); the abstract does not say whether person-detection time is included. Supervisor to be told of the switch from AlphaPose.

## 2.5 Preprocessing of Skeleton Data

### 2.5.1 Person selection and missing joints

Pose estimators sometimes miss joints or detect more than one person. Yan et al. (2018) keep the person with the highest average confidence when a clip contains several people. For missing joints, the methods catalogued by Hoang et al. (2023) include dropping the skeletons of other people and filling gaps by linear interpolation. Inturi et al. (2023a) replace a missing joint by the average of the previous and next frames. Raza et al. (2023) apply linear interpolation over groups of 100 images and report that missing keypoints fell from 22.38% to 13.4% after their position normalisation and to 1.8% after interpolation.

### 2.5.2 Normalisation

Normalisation makes skeletons comparable across people and camera distances. Hoang et al. (2023) list several methods: relative to the mid-hip point, relative to the video resolution, min-max scaling and the RP normalisation of Raza et al. (2023), which moves the skeleton so that the hip centre sits at the centre of the image. The survey states that these methods have not been properly compared with one another. In the ablation of Raza et al. (2023) on UR-Fall, accuracy rose from 94.87% with no normalisation to 96.12% with normalisation and interpolation. The differences are about one percentage point on a small dataset, so it is difficult to judge whether they would hold under a stricter test protocol.

### 2.5.3 Windowing and labelling

A fall is a short event, so a classifier looks at a window of consecutive frames. Raza et al. (2025) use a window whose length equals the frame rate multiplied by a number of seconds, for example 25 frames at 25 frames per second, and label each window by the majority of its frames. Inturi et al. (2023a) instead sample 100 frames from each whole video and make one decision per video. A whole-video decision cannot be made until the video has ended, so such a method cannot raise an alarm while the fall is happening. A sliding window with a stated decision delay is needed for real-time use.

## 2.6 Temporal Classifiers for Fall Detection

Temporal classifiers fall into two groups. Handcrafted-feature classifiers use measurements chosen by the designer, and deep learning classifiers, such as recurrent networks, graph convolutional networks and transformers, learn their own features from the skeleton sequence. This project develops one classifier from the first group and two from the second, a recurrent network and a graph convolutional network, so that both approaches are compared on the same skeleton data.

### 2.6.1 Handcrafted features with classical classifiers

In this approach the designer chooses measurements that describe a fall, such as body tilt, the ratio of body width to height, and the speed and acceleration of the hips, and passes them to a classical classifier such as a decision tree or a random forest (Hoang et al., 2023). The result can be explained, because the contribution of each feature can be inspected, and it needs little training data.

Inturi et al. (2023a) are a representative example. They take 17 keypoints from AlphaPose, use 13 of them and compute two more (the centre of the spine and the centre of the ankles), giving 15 points grouped into five body segments: two arms, two legs and a line from the head through the spine to the ankles. For each segment they compute the length, the inclination to the horizontal axis and the angle inside the segment, giving 15 features for each of 100 frames per video. On UP-Fall, gradient boosting reached 98.32% accuracy, with sensitivity of 98.11% and specificity of 98.30%, followed by random forest at 96.43% and a decision tree at 88.39%. The reported confusion matrix covers 112 test samples, the split ratio is not stated, no timing is reported, and the decision is made per whole video, as noted in Section 2.5.3.

### 2.6.2 Recurrent neural networks

Recurrent networks are a deep learning approach and include the long short-term memory (LSTM) network and the gated recurrent unit (GRU). They read a sequence one step at a time and keep a memory of what came before, so they can learn how joint positions change over a window without hand-designed features. Both appear among the methods reviewed by Hoang et al. (2023), who note that in one study a four-layer LSTM did worse than a three-layer one, so extra depth does not guarantee better results. Inturi, Manikandan and Garrapally (2023b) combine skeleton keypoints with an LSTM network for fall detection.

### 2.6.3 Graph convolutional networks

Graph convolutional networks are a deep learning approach that suits skeleton data, because a skeleton is naturally a graph, with joints as nodes and bones as edges. Yan et al. (2018) introduced the spatial temporal graph convolutional network (ST-GCN) for skeleton-based action recognition, which applies convolutions over the graph for spatial structure and along time for movement, without hand-made body parts. Their network has nine layers with 64, 128 and 256 channels and a temporal kernel of size nine, and it reached 81.5% (cross-subject) and 88.3% (cross-view) accuracy on NTU-RGB+D and 30.7% top-1 accuracy on Kinetics. It was designed for general actions and has no fall class, and its code is public. Raza et al. (2025) used a ten-layer ST-GCN for fall detection and obtained their best UR-Fall result with it, 98.43% accuracy.

### 2.6.4 Transformers

Transformers model a sequence by letting every time step attend to every other. Raza et al. (2023) proposed a transformer encoder for skeleton-based fall detection on BlazePose features and reported 96.12% accuracy on UR-Fall and 97.36% on UP-Fall. In the larger comparison by Raza et al. (2025), the vision transformer was among the weakest of the eight classifiers, at about 94% to 97%. Transformers are therefore not a priority in this project.

### 2.6.5 Comparative studies

Raza et al. (2025) compared five pose estimators (AlphaPose, OpenPose, BlazePose, OpenPifPaf and HRNet) with eight classifiers (random forest, k-nearest neighbours, multilayer perceptron, support vector machine, RNN, LSTM, ST-GCN and vision transformer) on UR-Fall, UP-Fall and Le2i. Nearly every combination scored between 95% and 99%. The best results were 98.43% for ST-GCN on UR-Fall, 99.33% for random forest on UP-Fall and 98.90% for an RNN on Le2i. The study used a 70/30 split and 10-fold cross-validation without stating whether the splits were made by subject or by video, so windows from the same person or video may have appeared in both training and test sets. It reported accuracy, F1 and confusion matrices but no timing, and it lists edge deployment as future work. The text and tables of the paper also do not always agree on which estimator produced which result, so its figures are treated with caution here. The main message is that many methods work about equally well under a lenient protocol, and that a stricter protocol is needed to tell them apart.

## 2.7 Datasets

Four public datasets are most often used in skeleton-based fall detection: MultiCam, Le2i, URFD and UP-Fall (Hoang et al., 2023). This project uses the last three, as summarised in Table 2.2. All of them contain acted falls recorded under controlled conditions.

**Table 2.2: Public datasets used in this project**

| Dataset | Source | Content | Role in this project |
| --- | --- | --- | --- |
| UP-Fall | Martínez-Villaseñor et al. (2019) | 17 volunteers, 11 activities, 3 trials each (559 trials from the lateral camera and 558 from the frontal camera after missing data); PNG image sequences at about 18 frames per second | Training and subject-wise testing |
| URFD | Kwolek and Kepski (2014) | 70 sequences (30 falls, 40 daily activities); RGB image sequences from the camera parallel to the floor | Cross-dataset test only |
| Le2i | Charfi et al. (2013) | Videos; the count differs by source (191 in Hoang et al., 2023) | Cross-dataset test only |

UP-Fall was recorded with 17 healthy volunteers, 9 male and 8 female, aged 18 to 24. Each performed 11 activities, five types of fall and six daily activities, three times each, which would give 561 trials per camera. Some trials are missing, so 559 are available from the lateral camera and 558 from the frontal camera (Martínez-Villaseñor et al., 2019). Two cameras were placed 1.82 m above the floor, one lateral and one frontal. The camera data are stored as zipped PNG images at about 18 frames per second, not as video files (Martínez-Villaseñor et al., 2019). The real rate varies a little between trials, so in this project it is measured for each trial from the image timestamps. The daily activities include sitting, lying and picking up objects, which resemble falls and make the dataset suitable for studying false alarms.

The counts for Le2i differ between sources: Hoang et al. (2023) give 191 videos, while Alam et al. (2022) give a different number of daily-activity videos. The number is therefore confirmed from the downloaded files before use.

The survey states that there are no standard training and test splits for these datasets (Hoang et al., 2023). In an example it cites, one method (Zahan et al.) scored 100% on URFD but 88.7% accuracy, with 92.94% sensitivity and 85.15% specificity, on UP-Fall with a cross-trial split. The two figures come from different datasets and splits, so they cannot be compared directly, and a single headline accuracy says little about how a method will perform elsewhere.

## 2.8 Evaluation Measures

### 2.8.1 Detection measures

Each test window is either a real fall or not, and the classifier either signals a fall or not. This gives four counts: true positives (TP, falls detected), false negatives (FN, falls missed), false positives (FP, false alarms) and true negatives (TN, non-falls correctly ignored). The measures used in this project are defined from these counts in Table 2.3.

**Table 2.3: Measures used to evaluate fall detection**

| Measure | Definition | Meaning |
| --- | --- | --- |
| Sensitivity (recall) | TP / (TP + FN) | Share of real falls that are detected |
| Specificity | TN / (TN + FP) | Share of non-falls that are correctly ignored |
| Precision | TP / (TP + FP) | Share of alarms that are real falls |
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Share of all windows classified correctly |
| G-mean | Square root of (sensitivity × specificity) | Balance between detecting falls and ignoring non-falls |
| F1 | 2 × precision × recall / (precision + recall) | Balance of precision and recall |
| F2 | 5 × precision × recall / (4 × precision + recall) | Like F1 but gives more weight to recall |
| False alarms per hour | FP / hours of footage | Number of false alarms for each hour of monitoring |

Accuracy alone can mislead when falls are rare. A classifier that never signals a fall on a test set with 50 falls among 500 windows scores 90% accuracy and has a sensitivity of zero. For this reason sensitivity and specificity are reported together, with the geometric mean (G-mean) as a summary. F2 treats recall as twice as important as precision, which suits fall detection because a missed fall costs more than a false alarm, and Hoang et al. (2023) recommend F2 over F1. The false-alarm rate per hour is added because a system with high specificity can still alarm often if it classifies many windows per hour.

### 2.8.2 Evaluation protocols

Under a subject-wise protocol, the people in the test data never appear in the training data, so the classifier is tested on people it has not seen. Splitting by clip or by window is easier, because windows from the same video overlap and resemble each other. If some are in the training set and others in the test set, the test is contaminated and the scores are inflated. This is known as window leakage. Cross-dataset testing, where a classifier trained on one dataset is tested on another without retraining, is a further check, because it changes the room, the camera and the people. The studies reviewed in this chapter rarely use either check, and the survey identifies the lack of standard protocols as a problem (Hoang et al., 2023).

## 2.9 Edge Computing and Processing Speed

Edge computing runs the processing on a small device near the data source instead of a remote server. For fall detection the reasons are short delay, no need to send continuous video over a network, and keeping images on the premises. The cost is limited computing power, memory and energy, so the full pipeline has to be fast enough on the chosen device.

Three quantities describe the speed. End-to-end frames per second is the number of frames processed per second from raw frame to decision. Latency is the time from the moment a fall happens in front of the camera to the moment the system signals it. It includes the time spent waiting for a window of frames to fill, as well as the processing time. Peak memory is the highest memory used during a run. To be meaningful, a measurement must include pose extraction and state the device and power mode.

The evidence on speed is thin. Hoang et al. (2023) report that pose estimation took about 90% of the pipeline time in one study, that classifiers ran in about 1 ms, and that most papers report no speed at all, while those that do use inconsistent hardware and definitions. Inturi et al. (2023a), Raza et al. (2023) and Raza et al. (2025) give no timing. An early exception on the hardware side is Kwolek and Kepski (2014), who targeted an embedded platform, although with depth maps and an accelerometer instead of skeletons from RGB video. Because the pose estimator dominates the time, the speed of a classifier alone says little about whether a system can run on an edge device.

## 2.10 Summary of Related Studies

**Table 2.4 summarises the skeleton-based studies reviewed above. The study by Yan et al. (2018) is not specific to falls and is included because ST-GCN is one of the classifiers used in this project.**

**Table 2.4: Summary of the reviewed studies**

| Study | Pose estimator | Classifier | Dataset | Reported result | Timing |
| --- | --- | --- | --- | --- | --- |
| Inturi et al. (2023a) | AlphaPose | Gradient boosting, random forest, decision tree | UP-Fall | 98.32% accuracy (gradient boosting) | None |
| Raza et al. (2023) | BlazePose | Transformer encoder | UR-Fall, UP-Fall | 96.12% and 97.36% accuracy | None |
| Raza et al. (2025) | Five estimators | Eight classifiers | UR-Fall, UP-Fall, Le2i | 98.43%, 99.33% and 98.90% (best) | None |
| Hoang et al. (2023) | Survey | About 25 methods | MultiCam, Le2i, URFD, UP-Fall | Many methods above 98% accuracy | Rarely |
| Yan et al. (2018) | Not fall-specific | ST-GCN | NTU-RGB+D, Kinetics | 81.5% and 88.3% (NTU); 30.7% top-1 (Kinetics) | Not stated |
| Not stated |

## 2.11 Research Gap

The survey by Hoang et al. (2023) covers work up to 2023, and the gaps below are drawn from the studies reviewed in this chapter.

- Lenient evaluation. Most studies report 95% to 100% accuracy under random, window-level or unstated splits. Subject-independent and cross-dataset tests are rare, and the same method can score very differently on different datasets and splits, for example 100% on URFD and 88.7% on UP-Fall.
- Few fair comparisons of handcrafted and deep classifiers. The survey found no study that compared them on the same skeleton data under the same settings (Hoang et al., 2023). Raza et al. (2025) have since compared classical and deep classifiers on the same data, but with splits that may not have been made by subject and without any timing.
- Edge speed is rarely measured. Most studies report no timing, and those that do use inconsistent hardware and definitions, although pose estimation takes most of the time.
- No failure analysis. Pose estimators are known to struggle with falling and lying bodies, but the effect on fall decisions is not quantified, and hard negatives such as sitting, bending and lying down are rarely reported separately.
- Thin measures. Accuracy and F1 dominate, while sensitivity, specificity, false alarms and F2 are better suited to a rare and costly event.
- Real-time validity. Some methods classify whole videos, which cannot work live, and few state the delay between a fall and the decision.

This project addresses these gaps by comparing a handcrafted classifier with deep learning classifiers (recurrent and graph-convolutional) on the same skeleton data under one subject-independent protocol, with cross-dataset tests, hard-negative analysis, the measures above, a sliding window with a stated delay, and end-to-end speed on edge computing hardware.

## 2.12 Chapter Summary

This chapter reviewed fall detection systems, vision-based and skeleton-based detection, pose estimators, skeleton preprocessing, temporal classifiers, datasets, evaluation measures and edge computing. The reviewed studies report high accuracy, but they mostly use lenient splits, compare few classifier types under equal conditions and say little about speed. These findings lead to the research gap in Section 2.11, which the methodology in Chapter Three is designed to address.
