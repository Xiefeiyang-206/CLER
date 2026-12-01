# CLER: Classroom Learning Engagement Recognition

Lightweight recognition of student learning engagement from far-field classroom videos.
This repository currently provides **descriptive pseudocode** for the core pipeline and
**synthetic (de-identified) sample data**. Full implementation and real data will be
released in a future update.

> **Note on data privacy.** No real student faces or raw videos are distributed here.
> The sample files under `samples/` are entirely synthetic, generated only to illustrate
> the expected data format. The paper's figures use the public
> [Classroom Student Engagement Dataset](https://www.kaggle.com/datasets/mustafaxgm/classroom-student-engagement-dataset).

## Pipeline overview

The method decouples single-frame discrimination from temporal-stability optimization:

1. **Far-field face detection and alignment** — YOLOv8n-Face candidates followed by
   neighborhood-restricted block scanning and MediaPipe FaceMesh keypoint alignment.
2. **Multi-source feature extraction** — a 38-dimensional interpretable geometric
   feature set (EAR, head pose, gaze, structure proportions, ...) plus an appearance
   branch.
3. **Calibration and evidence fusion** — per-branch temperature scaling, then a
   weighted geometric mean in the log domain (Bayesian-style evidence accumulation),
   with an optional covariance-aware penalty.
4. **Sparse sampling and temporal aggregation** — second-level keyframe sampling with a
   K-frame sliding window; equal-weight or time-decay log-domain aggregation.

## Repository structure

```
.
├── pseudocode/
│   ├── 01_detection_alignment.py   # cascaded face detection + keypoint alignment
│   ├── 02_feature_extraction.py    # 38-D geometric features
│   ├── 03_calibration_fusion.py    # temperature scaling + Bayesian evidence fusion
│   └── 04_temporal_aggregation.py  # sparse sampling + K-frame window decision
├── samples/
│   ├── sample_geometric_features.csv   # synthetic 38-D features (de-identified)
│   └── sample_branch_probabilities.csv # synthetic per-branch class probabilities
└── README.md
```

The files in `pseudocode/` are intentionally **illustrative, not runnable**: they show
the exact formulas and control flow described in the paper, with arrays/placeholders
instead of trained models, so that no proprietary code or weights are exposed.

## Label mapping

The 8 fine-grained behaviors of the source dataset are aggregated into 3 classes:

| Class | Meaning |
|-------|---------|
| `engaged` | sustained task-oriented behavior |
| `neutral` | low-intensity behavior not deviating from the task |
| `fatigue/distraction` | behavior deviating from the task |

The model output is a **behavioral-engagement proxy derived from facial observations**;
it does not explain a student's internal cognitive or emotional state.

## Evaluation protocol

Seat-grouped five-fold cross-validation (to avoid homologous sample leakage), reporting
frame-level and K=9 joint-window accuracy. See the paper for full results.

## Citation

If you use these ideas, please cite the associated paper (details to be added in the
next release).

## Status

- [x] Core-method pseudocode
- [x] Synthetic de-identified sample data
- [ ] Full implementation (planned)
- [ ] Real de-identified data release (planned)
