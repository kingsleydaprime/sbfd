# Chapter 1: Introduction

## 1.1 Background of the Study

Falls are a major cause of injury and death, and the burden falls most heavily on older people. The World Health Organization (WHO) reports approximately 842,000 deaths from falls worldwide in 2023, and about 71% of these deaths occurred among adults aged 60 years and older (WHO, 2026). The population at risk is also growing. The number of people aged 60 years and older is projected to rise from 1 billion in 2020 to 1.4 billion in 2030, and to double to 2.1 billion by 2050 (WHO, 2025). As more people live to older ages, more falls will occur in hospitals, care homes and private homes.

The harm from a fall depends partly on how quickly help arrives. A person who has fallen may be injured or confused, and may be unable to get up or to call for help. Automatic fall detection systems aim to shorten the time between a fall and the arrival of help by recognising the fall without waiting for the person to raise an alarm.

Fall detection systems are commonly grouped by how they sense a fall. Wearable systems use sensors attached to the body, such as accelerometers, and depend on the person wearing and charging the device. Ambient systems place sensors in the environment, for example in floors or beds. Vision-based systems use cameras and analyse the images to decide whether a fall has happened. Igual, Medrano and Plaza (2013) review the challenges and trends across these approaches. A camera can monitor a whole room without any device on the person, which makes vision-based detection attractive for wards and care homes. Its disadvantages include sensitivity to lighting and occlusion, and concerns about privacy.

Skeleton-based detection is one way of using cameras. A pretrained human pose estimator locates body joints, such as the shoulders, hips, knees and ankles, in every video frame. The joints form a skeleton, and a classifier examines a sequence of skeletons to decide whether the person has fallen. Because the classifier works with joint positions instead of the images themselves, it does not see clothing or background directly, and the data it handles are much smaller than video. However, any mistakes the pose estimator makes are passed on to the classifier. Hoang et al. (2023) review skeleton-based fall detection in RGB video and tabulate about 25 methods, many of which report accuracy above 98%.

Where the computation takes place also matters. Edge computing processes the video on a small device near the camera instead of sending it to a remote server. This reduces delay, avoids continuous video upload and keeps images on the premises. A fall detector must react within seconds, so the speed of the complete pipeline on such a device is a practical requirement. Speed is rarely reported: Hoang et al. (2023) note that most studies give no processing speed, and in the one study they cite, pose estimation took about 90% of the processing time.

This project develops and evaluates a skeleton-based fall detection classifier with edge deployment in mind. It compares a handcrafted-feature classifier with deep learning classifiers, a recurrent network and a graph-convolutional network, on the same skeleton data, tests them on people the models have not seen, and measures the speed of the complete pipeline on edge computing hardware.

## 1.2 Statement of the Problem

Falls are a major cause of injury and death among older people, and the number of people aged 60 and above is projected to reach 1.4 billion by 2030 (WHO, 2025), so automatic fall detection is increasingly needed in hospitals, care homes and private homes. Camera-based skeleton detection, where a pose estimator extracts body joints and a classifier decides fall or not fall, has become a main approach, with published accuracies often above 95%. However, most studies test on people seen during training, rarely compare simple handcrafted classifiers with deep networks fairly, and seldom measure speed on edge hardware, even though pose estimation alone took about 90% of processing time in one study (Hoang et al., 2023). Therefore, there is a need for a skeleton-based fall detection system that is evaluated on unseen subjects and benchmarked end to end on edge computing hardware, so that the simplest classifier that is both accurate and fast enough can be chosen for real deployment.

## 1.3 Aim and Objectives

### 1.3.1 Aim

To develop and evaluate a classifier (handcrafted and deep learning) for a skeleton-based human fall detection system that gives the optimal balance of detection performance on unseen subjects and processing speed on edge computing hardware.

### 1.3.2 Objectives

The objectives of the study are:

1. To process fall videos from public datasets into skeleton sequences, which record the positions of the body's joints over time, for use in developing a classifier.
2. To identify the key features in the skeleton data that separate a fall from normal movement.
3. To develop fall detection classifiers: one that learns from the selected features (handcrafted features with a tree-based model) and others that learn directly from the skeleton data (deep learning).
4. To evaluate and validate the classifiers developed in objective 3 on unseen subjects, and to measure their processing speed on edge computing hardware.

## 1.4 Scope and Limitations

### 1.4.1 Scope

The study covers the following.

- The vision model and its evaluation. An alarm or notification system is outside the scope of the project.
- Single-person fall detection from RGB video, using two-dimensional skeletons produced by two pretrained pose estimators, one accurate and one lightweight. The pose estimators are used as released and are not retrained.
- Temporal classifiers of two kinds: handcrafted features with a tree-based model, and deep learning, namely a recurrent network and a graph-convolutional network.
- Training and testing on the UP-Fall dataset with subject-wise splits, and testing without retraining on the URFD and Le2i datasets.
- Measurement of end-to-end speed, latency and memory on edge computing hardware and a personal computer. The specific hardware is not fixed in advance and depends on what is available to the project.

### 1.4.2 Limitations

- The public datasets contain falls acted by volunteers. UP-Fall, for example, was recorded with 17 healthy young adults aged 18 to 24 (Martínez-Villaseñor et al., 2019), so the results do not describe how the system would behave with elderly or frail patients.
- No real patient data are used, because that would need hospital ethics approval and patient consent. The system is also tried live on a volunteer, but this is a demonstration with a small number of people. It does not replace a clinical evaluation, and no claim of clinical performance is made.
- Two-dimensional skeletons depend on the camera position. Multi-person scenes and three-dimensional pose are not addressed.
- The choice of edge hardware depends on what the department can provide, and the live test requires the written consent of every volunteer.

## 1.5 Significance of the Study

For researchers, the study provides a comparison of a handcrafted classifier and deep learning classifiers (recurrent and graph-based) under one strict protocol, with the same skeleton data, splits and measures for all of them. Published comparisons often differ in their splits and metrics, which makes their results hard to set side by side (Hoang et al., 2023). Testing on unseen subjects and on other datasets gives a more realistic estimate of how well each classifier generalises.

For people who build and deploy fall detectors, the study reports the speed, latency and memory of the complete pipeline, with pose extraction included, on edge computing hardware. This allows the cost of each classifier to be weighed against its accuracy. For care settings, the drop in performance from the training dataset to other datasets shows what to expect, and what should be tested, before a system is used with real patients.

## 1.6 Overview of the Methodology

The work follows a pipeline. Videos or image sequences from the datasets are passed through each pose estimator, and the skeletons are saved to files so that pose estimation runs once per video. The skeletons are resampled to 15 frames per second, cleaned by selecting the person and filling short gaps, normalised relative to the hip position and torso length, and cut into overlapping two-second windows, with a new window starting every 0.4 seconds. Each window is labelled fall or not fall. A handcrafted-feature classifier with a tree-based model and two deep learning classifiers, a recurrent network and a graph-convolutional network, are then trained on the same windows. Training uses the UP-Fall dataset, and splits are made by subject, in five subject-grouped folds, so that no person appears in both the training and the test data. The trained classifiers are then tested without retraining on the URFD and Le2i datasets. Detection performance is measured with sensitivity, specificity, G-mean, F2 and false alarms per hour, and the speed of the whole pipeline is measured on the target devices. The details are given in Chapter Three.

> NOTE (9 Dec 2026): the protocol now uses **2 s windows** with a 0.5 s stride, after resampling to 15 fps. Update "windows of about one second" in the paragraph above. Done 17 Dec 2026.
> NOTE (15 Dec 2026): stride changed from 0.5 s to **0.4 s** (6 frames at 15 fps), because 0.5 s is 7.5 frames and a window cannot start halfway through a frame. Changed before any training; see the change log in `docs/protocol.md`.

## 1.7 Organisation of the Report

This report has five chapters. Chapter One introduces the study, states the problem, aim and objectives, and sets out the scope. Chapter Two reviews the literature on fall detection, pose estimation, skeleton preprocessing, temporal classifiers, datasets and evaluation, and identifies the research gap. Chapter Three describes the design and implementation of the system. Chapter Four presents and discusses the results. Chapter Five gives the conclusions and recommendations for further work.
