"""Presentation demo (2 Dec 2026): a small handcrafted-feature fall classifier on the skeletons we have.

NOT the final method. It is a quick end-to-end proof that the pipeline works:
skeletons (.npz) -> 13 joints -> clean + normalise -> 1 s windows -> features -> random forest
-> leave-one-sequence-out test (each sequence is tested by a model that never saw it).

Run from the project root:
    uv run python -m sbfd.demo

Writes results and a plot to experiments/2026-12-02-demo/.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier

SKEL = Path("data/skeletons/mediapipe_lite")
RAW = Path("data/raw")
OUT = Path("experiments/2026-12-02-demo")

# The 13 joints (MediaPipe index): nose, shoulders, elbows, wrists, hips, knees, ankles.
KEEP = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
NOSE, LSH, RSH, LHIP, RHIP = 0, 1, 2, 7, 8  # positions inside KEEP

WINDOW_S = 1.0
STRIDE_S = 0.25


# ---------- labels: 1 = falling, 0 = anything else ----------

def urfd_labels(name: str, n: int) -> np.ndarray:
    lab = np.zeros(n, dtype=int)
    if name.startswith("adl"):
        return lab  # daily activities: no fall frames
    seq = name.replace("-cam0-rgb", "")
    with open(RAW / "urfd/urfall-cam0-falls.csv") as f:
        for row in csv.reader(f):
            if row[0] == seq and 1 <= int(row[1]) <= n:
                lab[int(row[1]) - 1] = 1 if int(row[2]) == 0 else 0  # 0 = "falling" in URFD
    return lab


def upfall_labels(name: str, n: int) -> np.ndarray:
    trial = name.replace("Camera1", "").replace("Camera2", "")
    with open(RAW / f"upfall/{trial}.csv") as f:
        rows = list(csv.reader(f))[2:]
    tags = np.array([int(r[-1]) for r in rows])
    lab = ((tags >= 1) & (tags <= 5)).astype(int)  # tags 1-5 are the fall activities
    if len(lab) != n:
        m = min(len(lab), n)
        lab = np.concatenate([lab[:m], np.zeros(n - m, dtype=int)])
    return lab


# ---------- preprocessing ----------

def clean(kp: np.ndarray) -> np.ndarray:
    """Keep 13 joints, x/y only, fill missing frames by linear interpolation over time."""
    xy = kp[:, KEEP, :2].astype(float)
    t = np.arange(len(xy))
    for j in range(xy.shape[1]):
        for c in range(2):
            v = xy[:, j, c]
            ok = ~np.isnan(v)
            if ok.sum() >= 2:
                xy[:, j, c] = np.interp(t, t[ok], v[ok])
            elif ok.sum() == 1:
                xy[:, j, c] = v[ok][0]
            else:
                xy[:, j, c] = 0.0
    return xy


def normalise(xy: np.ndarray) -> np.ndarray:
    """Divide by the sequence's median torso length, so a person near or far from the camera looks the same."""
    hip = xy[:, [LHIP, RHIP]].mean(1)
    sh = xy[:, [LSH, RSH]].mean(1)
    torso = np.nanmedian(np.linalg.norm(sh - hip, axis=1))
    return xy / max(torso, 1e-6)


# ---------- features (one row per window) ----------

FEATURES = [
    "hip_drop",            # how far the hips moved down over the window
    "max_hip_down_speed",  # fastest downward hip movement
    "max_hip_down_accel",
    "head_drop",
    "max_head_down_speed",
    "torso_angle_start",   # 0 = upright, 90 = lying flat
    "torso_angle_end",
    "torso_angle_change",
    "aspect_start",        # body box width / height
    "aspect_end",
    "aspect_change",
    "hip_y_std",
]


def torso_angle(w: np.ndarray) -> np.ndarray:
    d = w[:, [LSH, RSH]].mean(1) - w[:, [LHIP, RHIP]].mean(1)
    return np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1]) + 1e-9))


def window_features(w: np.ndarray, fps: float) -> list[float]:
    hip_y = w[:, [LHIP, RHIP], 1].mean(1)  # image y grows downward, so "down" is positive
    head_y = w[:, NOSE, 1]
    v = np.diff(hip_y) * fps
    a = np.diff(v) * fps if len(v) > 1 else np.zeros(1)
    hv = np.diff(head_y) * fps
    ang = torso_angle(w)
    span = w.max(1) - w.min(1)
    asp = span[:, 0] / (span[:, 1] + 1e-6)
    return [
        hip_y[-1] - hip_y[0], v.max(), a.max(),
        head_y[-1] - head_y[0], hv.max(),
        ang[0], ang[-1], ang[-1] - ang[0],
        asp[0], asp[-1], asp[-1] - asp[0],
        hip_y.std(),
    ]


def windows(xy: np.ndarray, lab: np.ndarray, fps: float):
    L = int(round(WINDOW_S * fps))
    S = max(1, int(round(STRIDE_S * fps)))
    X, y, t_end = [], [], []
    for s in range(0, len(xy) - L + 1, S):
        X.append(window_features(xy[s:s + L], fps))
        y.append(int(lab[s:s + L].mean() >= 0.5))  # "fall" if at least half the window is falling
        t_end.append((s + L) / fps)
    return np.array(X), np.array(y), np.array(t_end)


# ---------- main ----------

def load_all():
    seqs = []
    for f in sorted(SKEL.glob("*/*.npz")):
        d = np.load(f, allow_pickle=True)
        kp, fps = d["keypoints"], float(d["fps"])
        name, ds = f.stem, f.parent.name
        lab = urfd_labels(name, len(kp)) if ds == "urfd" else upfall_labels(name, len(kp))
        xy = normalise(clean(kp))
        X, y, t = windows(xy, lab, fps)
        if len(X) == 0:
            continue
        seqs.append(dict(name=name, ds=ds, X=X, y=y, t=t, fps=fps,
                         is_fall_seq=bool(lab.any()), pose_ms=float(np.nanmean(d["ms_per_frame"]))))
    return seqs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seqs = load_all()
    print(f"{len(seqs)} sequences, {sum(len(s['y']) for s in seqs)} windows, "
          f"{sum(int(s['y'].sum()) for s in seqs)} fall windows\n")

    tp = fp = tn = fn = 0
    rows, clf_ms = [], []
    for i, test in enumerate(seqs):
        train = [s for j, s in enumerate(seqs) if j != i]
        Xtr = np.vstack([s["X"] for s in train])
        ytr = np.concatenate([s["y"] for s in train])
        model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0)
        model.fit(Xtr, ytr)
        t0 = time.perf_counter()
        p = model.predict_proba(test["X"])[:, 1] if len(model.classes_) == 2 else np.zeros(len(test["X"]))
        clf_ms.append((time.perf_counter() - t0) * 1000 / len(test["X"]))
        pred = (p >= 0.5).astype(int)
        test["p"] = p
        tp += int(((pred == 1) & (test["y"] == 1)).sum())
        fp += int(((pred == 1) & (test["y"] == 0)).sum())
        tn += int(((pred == 0) & (test["y"] == 0)).sum())
        fn += int(((pred == 0) & (test["y"] == 1)).sum())
        alarm = bool(pred.any())
        verdict = ("detected" if alarm else "MISSED") if test["is_fall_seq"] else ("false alarm" if alarm else "ok, no alarm")
        rows.append((test["name"], "fall" if test["is_fall_seq"] else "normal", verdict))

    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    lines = ["Per sequence (each tested by a model that never saw it):"]
    lines += [f"  {n:40s} {kind:7s} -> {v}" for n, kind, v in rows]
    lines += [
        "",
        "Per window:",
        f"  sensitivity (falls caught)        {sens:.1%}  ({tp}/{tp + fn})",
        f"  specificity (normal left alone)   {spec:.1%}  ({tn}/{tn + fp})",
        "",
        "Speed on this laptop:",
        f"  pose estimation (MediaPipe lite)  {np.mean([s['pose_ms'] for s in seqs]):.1f} ms per frame",
        f"  classifier                        {np.mean(clf_ms):.3f} ms per window",
    ]
    report = "\n".join(lines)
    print(report)
    (OUT / "results.txt").write_text(report + "\n")

    # Importance of each feature, trained on everything
    model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0)
    model.fit(np.vstack([s["X"] for s in seqs]), np.concatenate([s["y"] for s in seqs]))
    order = np.argsort(model.feature_importances_)[::-1]
    imp = "\n".join(f"  {FEATURES[k]:22s} {model.feature_importances_[k]:.3f}" for k in order)
    print("\nMost useful features:\n" + imp)
    (OUT / "results.txt").write_text(report + "\n\nMost useful features:\n" + imp + "\n")

    # Plot: fall probability over time for each sequence
    n = len(seqs)
    cols = 2
    rws = (n + cols - 1) // cols
    fig, axes = plt.subplots(rws, cols, figsize=(11, 2.2 * rws), squeeze=False)
    for ax, s in zip(axes.flat, seqs):
        ax.fill_between(s["t"], 0, s["y"], step="post", color="#f4b6b6", label="true fall")
        ax.plot(s["t"], s["p"], color="#1f4e9c", lw=1.8, label="model's fall probability")
        ax.axhline(0.5, color="grey", ls="--", lw=0.8)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(s["name"], fontsize=9)
        ax.set_xlabel("time (s)", fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fall_probability.png", dpi=130)
    print(f"\nSaved {OUT / 'results.txt'} and {OUT / 'fall_probability.png'}")


if __name__ == "__main__":
    main()
