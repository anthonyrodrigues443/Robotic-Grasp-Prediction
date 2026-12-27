# Experiment Log — Robotic Grasp Prediction (DL-3)

Running log of every experiment. Most-recent phase on top. Numbers here are
the *source of truth* — anything that ends up in a LinkedIn post or the
project README is cross-checked against this file.

---

## Phase 6 — 2026-05-30 — Production pipeline + Streamlit UI

**What shipped:** config-driven train/evaluate/predict pipeline + a Streamlit
demo + an HF-format model card, all wrapping the Phase-4 champion
(`P4_tuned_champion.pt`, global ResNet-18 regressor). No weights were retrained.

**Verification (the experiment of the day):** does the *saved artifact*
reproduce the Phase-4 headline from a cold load? Loaded the `state_dict` into a
fresh model and scored folder-03 (n=100) under the Jiang metric via two
independent harnesses on two devices:

| Harness | Device | Jiang acc | Median IoU | Median angle err |
|---------|--------|----------:|-----------:|-----------------:|
| `src/evaluate.py` (new production) | MPS | **0.770** | 0.396 | 5.5° |
| `trainer.evaluate` (research) | MPS | 0.770 | 0.396 | 5.5° |
| `trainer.evaluate` (research) | CPU | 0.770 | 0.396 | — |
| *Phase-4 report (in-session)* | MPS | *0.780* | *0.445* | *5.6°* |

**Finding:** both harnesses give 0.770, and so does the CPU run. They all give the model
plain RGB, so they had to agree. **Later correction:** the Phase 4 notebook trained and
scored this model with depth in the blue channel and got 0.780. So the app does not give
the model the input it was trained on. I have not retrained it on plain RGB yet. 0.770 is
what ships, so that is the number in the config, the model card and the UI. A local test
(`tests/test_production.py`) checks it, plus or minus 0.02.

**Latency (steady-state, warmup excluded, 50 runs):** MPS 7.1 ms/img
(141 img/s); CPU 327.7 ms/img. ≈5,800× faster than the Phase-5 GPT-5.5 grasp
call (≈41 s/img) at zero marginal cost.

**Suite:** 36 tests passing (33 prior + 3 production). Streamlit `AppTest`:
0 exceptions end-to-end.

---

## Phase 2 — 2026-05-26 — Five CNN/ViT architectures head-to-head

**Dataset / split:** unchanged from Phase 1 (Cornell archives 01–03, 300
images, object-wise split: folders 01–02 train / folder 03 test, 200 / 100
images).
**Metric (primary):** Jiang IoU > 0.25 AND angle err < 30°.
**Training:** 40 epochs, batch 16, AdamW + cosine LR schedule, horizontal-flip
augmentation only (no rotations/crops — kept minimal so the 5-way comparison
is about architecture, not augmentation). MPS (Apple Silicon) backend.
**Target encoding:** single positive grasp per image (the most central one),
6-vec `(cx, cy, w, h, sin(2θ), cos(2θ))` in the 224×224 resized frame. The
doubled-angle representation handles Cornell's 180° grasp symmetry without
the wrap discontinuity at ±π/2.

### Leaderboard

| Rank | Model | Acc | Median IoU | Median angle err | Params | Train s | Inf ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **M2 ResNet-18 Regressor** | **0.550** | 0.293 | **6.1°** | 11.2 M | 170.8 | 19.1 |
| 2 | M5 TinyViT (from scratch) | 0.470 | **0.364** | 36.8° | 2.0 M | 165.5 | 14.1 |
| 3 | M1 TinyRedmonCNN (from scratch) | 0.350 | 0.156 | 11.9° | 1.7 M | 126.8 | 8.8 |
| 4 | B3 depth + antipodal (Phase 1) | 0.170 | 0.159 | 37.0° | 0 | 0 | — |
| 5 | M3 ResNet-18 Hybrid (4-D reg + 18-way angle CE) | 0.130 | 0.004 | 8.6° | 11.2 M | 169.2 | 11.6 |
| 6 | B2 centre + median size (Phase 1) | 0.040 | 0.083 | 24.0° | 0 | 0 | — |
| 7 | B1 random rectangle (Phase 1) | 0.010 | 0.000 | 46.0° | 0 | 0 | — |
| 8 | M4 GGCNNTiny | 0.000 | 0.000 | 44.0° | 0.12 M | 201.6 | 12.0 |

### Failure-mode decomposition (Jiang sub-constraints, % of 100 test images)

| Model | both ok | angle ok / IoU low | IoU ok / angle wrong | both wrong |
|---|---:|---:|---:|---:|
| **M2 ResNet-18 Regressor** | **55** | 27 | 8 | 10 |
| M5 TinyViT | 41 | 5 | **38** | 16 |
| M1 TinyRedmonCNN | 35 | 35 | 5 | 25 |
| B3 depth + antipodal | 17 | 31 | 2 | 50 |
| M3 ResNet-18 Hybrid | 13 | **58** | 2 | 27 |
| B2 centre + median size | 4 | 49 | 9 | 38 |
| B1 random | 1 | 35 | 0 | 64 |
| M4 GGCNNTiny | 0 | 41 | 0 | 59 |

This table only looks at the label with the most overlap. On 6 of the 38 M5 photos another label
matched, so those 6 count as correct. That leaves 32 of its 53 misses.

### Key findings

1. **Headline: my 18-way angle classification head loses 42 pp to sin/cos
   regression on the same backbone.** M2 (ResNet-18 + 6-D continuous regression
   including sin/cos of doubled angle) hits 0.550; M3 (ResNet-18 + 4-D
   regression for cx/cy/w/h + 18-way cross-entropy for angle bin) collapses
   to 0.130. The angle head in M3 actually **works**: its median angle err is
   8.6°, close to M2's 6.1°. But **the regression head fails completely**: median
   IoU = 0.004 vs M2's 0.293. The cross-entropy loss on 11 examples-per-bin
   dominates the AdamW step direction; the regression branch gets effectively
   no gradient. This is the post-worthy result. The design that won is the one
   Redmon & Angelova used in 2015: the sine and cosine of twice the angle.

2. **M2 scored 20 points more than M1 (0.550 against 0.350).** M2 starts from
   ImageNet weights, but it is also a bigger, different network with a lower
   learning rate. So I cannot say all 20 points came from the weights.
   M1 is not a copy of Redmon & Angelova's 2015 setup. They pretrained on ImageNet
   and report 84.9 % on the full 885-image dataset. Phase 3's archives 04 to 10 will
   help with the data part by 3×ing the training set.

3. **The ViT and the CNN fail in opposite directions.** M5 TinyViT has the
   highest median IoU (0.36) of any model but a high median angle error (37°).
   Only M4 is worse (44°). 32 of TinyViT's 53 misses have enough overlap and
   the wrong angle, against 8 of 45 for M2. TinyViT learns *where* to grasp but not
   *how to orient*. M2 ResNet-18 has the inverted profile: 27 % "angle ok, IoU
   too low" vs M5's 5 %. The Phase-1 framing "localisation is the bottleneck" is
   upheld for CNNs and **inverted for transformers** at this scale.

4. **Too little overlap is the main miss for the champion.** On 27 of the 100
   test photos M2 gets the angle right and overlaps too little. That is 27 of
   its 45 misses.

5. **The 119k-parameter GG-CNN failed to learn at 0 % accuracy.** The output
   resolution is 218×218 vs the 224 input; the per-pixel quality map collapsed
   to near-uniform values across training (median IoU = 0.0 at test). Likely
   causes: (a) target Gaussian blobs at σ=4 px in a 218² grid are *very*
   sparse signal — 99.5 % of pixels are 0; (b) no skip connections to
   preserve spatial detail. Phase 3 will either properly weight the target
   sparsity (per-pixel class-balanced BCE) or add a U-Net skip path.
   **Later correction:** `ggcnn_decode` also draws every grasp 62.5 px tall, and
   the labels are about 24 px. So this score was not a fair test.

### What didn't work

- **M3 hybrid head.** The 18-way classification cross-entropy dominated the
  joint loss; the (cx, cy, w, h) regression head received almost no usable
  signal. I trained both losses together with equal weights, and the lesson is
  "joint multi-task losses on tiny datasets need very careful weighting."
  Phase 3 will either (a) drop the classification head entirely, (b) train the
  heads sequentially with the regression head frozen for the first N epochs, or (c) re-weight CE by
  1/N_examples_per_bin so the regression branch keeps capacity.
- **M4 GGCNNTiny.** As above — the per-pixel quality map collapsed. A 119 k
  parameter encoder-decoder on 200 images with no skip connections does not
  recover spatial structure.
- **Augmentations limited to flips.** With 200 training images and 11.2 M
  parameters, M2 may overfit. Its train loss ended at 0.040, and I did not save a
  test loss. Phase 3
  needs rotations, depth-channel input, and possibly random crops.

### Frontier reference (for context — Phase 5 will run head-to-head)

| Approach | Year | Object-wise acc | Notes |
|---|---:|---:|---|
| Lenz et al. (Cornell, deep) | 2014 | 75.6 % | first deep-learning result |
| Redmon & Angelova (single-shot CNN) | 2015 | 84.9 % | full Cornell 885 imgs. Their best model, MultiGrasp, gets 87.1 % |
| GG-CNN (Morrison) | 2018 | 69 % | per-pixel quality map |
| Zhang & Sun (Bilateral fusion) | 2023 | **97.8 %** | RGB-D fusion |
| **M2 ResNet-18 Regressor (this work, 200 imgs)** | **2026** | **55.0 %** | about 3.5× fewer training photos than Redmon (200 against 708 per fold) |

### Files

- `notebooks/phase2_multi_model.ipynb` (28 cells, 0 errors, 0 fake display-only,
  all training in cells, 3.2 MB executed notebook)
- `src/dataset.py`, `src/torch_models.py`, `src/trainer.py` — new
- `src/baselines.py` — fixed cv2.minAreaRect 90° angle branch (was inverted in
  Phase 1, verified empirically across 9 rotated-rectangle test cases)
- `tests/test_dataset_and_models.py` — 20 new unit tests (encode/decode round-trip,
  doubled-angle wraparound, angle-bin quantisation, model output shapes,
  param-count regression bounds, GG-CNN target map peak location)
- `results/metrics.json` — `phase_2` block appended
- `results/phase2_model_comparison.csv`
- `results/phase2_target_sanity.png`
- `results/phase2_accuracy_bar.png`
- `results/phase2_training_curves.png`
- `results/phase2_failure_decomposition.png`
- `results/phase2_champion_qualitative.png`
- `models/M2_ResNet18Regressor_phase2.pt` (44.8 MB, 11.2 M params, state_dict)
- `data/raw/cornell/archives_remaining/data{04..10}.tar.gz` — 2.85 GB,
  ~580 additional images downloaded in background ready for Phase 3 extraction

---

## Phase 1 — 2026-05-25 — Three non-learning baselines

**Dataset:** Cornell Grasping Dataset, archives 01–03 (300 images / 1 540
positive grasps / 881 negative grasps).
**Split:** object-wise; folders 01–02 train (200 images, 998 positives),
folder 03 test (100 images, 542 positives).
**Metric (primary):** Jiang IoU > 0.25 AND angle err < 30° (image-wise correctness).
**Secondary metrics:** median IoU on best-matching GT, median angle err.

### Leaderboard

| Rank | Baseline | Accuracy | Median IoU | Median angle err |
|---:|---|---:|---:|---:|
| 1 | B3 depth + antipodal heuristic | **17.0 %** | 0.159 | 37.0° |
| 2 | B2 image-centre + median size, angle=0 | 4.0 % | 0.083 | 24.0° |
| 3 | B1 random rectangle | 1.0 % | 0.000 | 46.0° |

### Failure-mode decomposition (% of held-out test, n = 100)

| failure mode | B1 random | B2 centre | B3 depth |
|---|---:|---:|---:|
| both ok (correct) | 1.0 | 4.0 | 17.0 |
| **angle ok, IoU too low** | 35.0 | **49.0** | 31.0 |
| IoU ok, angle wrong | 0.0 | 9.0 | 2.0 |
| both wrong | 64.0 | 38.0 | 50.0 |

### Published reference points (literature, same metric)

| Paper | Year | Object-wise | Image-wise |
|---|---|---:|---:|
| Lenz, Lee, Saxena | 2014 | 75.6 % | 73.9 % |
| Redmon & Angelova (direct regression, like my models) | 2015 | 84.9 % | 84.4 % |
| Redmon & Angelova (MultiGrasp, their best) | 2015 | 87.1 % | 88.0 % |
| Morrison (GG-CNN) | 2018 | 69 % | 73 % |
| Zhang & Sun (Bilateral fusion) | 2023 | 97.8 % | 99.4 % |

### Key findings

1. **Too little overlap is the bigger problem, but the angle is often wrong
   too.** Overlap was too low on 81 to 99 of the 100 photos, and the angle was
   wrong on 47 to 64. B2 (constant angle=0°) gets the angle right 53 % of the
   time. (I first wrote that right angle with too little overlap was the main
   miss for all three baselines. That is only true for B2.)
2. Cornell's *centring prior* buys only 3 pp over chance — grasps are
   scattered across each object's surface, not concentrated at its centroid.
3. B3 clears the centring prior by 13 pp and chance by 16 pp. It is still 59 pp
   behind the 2014 deep model, before any consideration of the 2023 paper.
   **Later correction:** B3 does not follow the object. Its depth limit has a unit
   error, so almost the whole table counts as the object. The 17.0 % is also from
   before the angle fix in Phase 2.

### Files

- `notebooks/phase1_baseline.ipynb`
- `results/metrics.json`
- `results/phase1_sample_grasps.png`
- `results/phase1_grasp_distributions.png`
- `results/phase1_baseline_comparison.png`
- `results/phase1_failure_decomposition.png`
- `results/phase1_depth_baseline_qualitative.png`
- `reports/day1_phase1_report.md`

## Phase 3 — full data + rotation aug + depth channel + multi-positive (2026-05-27)

Dataset: Cornell full 885 images (extracted archives 04–10). Object-wise: train=785, test=100 (folder 03 held out, same as Phase 2).

| Experiment | Accuracy | Δ vs P2 M2 (0.550) | Median IoU | Median angle err |
|---|---:|---:|---:|---:|
| E3.1_full_data | 0.730 | +0.180 | 0.405 | 10.5° |
| E3.2_rot_aug | 0.700 | +0.150 | 0.369 | 8.0° |
| E3.3_depth_blue | 0.710 | +0.160 | 0.420 | 9.9° |
| E3.4_multi_pos | 0.730 | +0.180 | 0.428 | 5.4° |
| E3.5_all_knobs | 0.770 | +0.220 | 0.404 | 4.9° |

**Object-wise champion:** E3.5_all_knobs at 0.770  (Δ +0.220 vs Phase-2 M2).

## Phase 4 - Optuna tuning + error analysis (2026-05-28)

Protocol: object-wise. TEST=folder 03 (n=100), VAL=folder 07 (Optuna objective), SEARCH-TRAIN=685, FULL-TRAIN=785. Optuna: 11 trials, 15-epoch proxy, TPESampler(seed=42).

**Best config:** `{'lr': 0.0011973917635685037, 'weight_decay': 0.0002607024758370766, 'rotation_deg': 30, 'batch_size': 16}` (val_acc=0.940).

| Experiment | Split | Accuracy | delta vs E3.5 (0.770) | Median IoU |
|---|---|---:|---:|---:|
| P4 tuned (40ep) | object | 0.780 | +0.010 | 0.445 |
| P4 tuned (25ep, ablation) | object | 0.750 | -0.020 | 0.404 |
| P4 4-ch depth (clean) | object | 0.700 | -0.070 | 0.402 |
| P4 4-ch depth (all-knobs) | object | 0.610 | -0.160 | 0.324 |
| P4 E3.5-cfg image-wise | image | 0.757 | -0.013 | 0.391 |

Failure decomposition (wrong/100): E3.5={'angle_ok_iou_low': 14, 'iou_ok_angle_wrong': 3, 'both_wrong': 6}, tuned={'angle_ok_iou_low': 10, 'iou_ok_angle_wrong': 6, 'both_wrong': 6}.

## Phase 5 — per-pixel paradigm switch + frontier-LLM head-to-head (2026-05-29)

Object-wise, TEST=folder 03 (n=100). All Phase-5 models are RGB-only. Three earlier runs with depth scored under the control (0.730). (Later correction: those runs were not fair, because the depth map was not flipped or turned with the photo.) Per-pixel target = multi-grasp quality/cos2θ/sin2θ/width maps painted from ALL positives (Morrison 2018); decode argmax→GraspRect→Jiang, the same scorer as the global head. Target painting cached once per dataset (hflip applied on the cached maps) for a ~3.7x epoch speedup.

**The Phase-4 plan predicted that a per-pixel model would get close to Redmon (0.849). Mine scored lower than the global regressor, but the test was not fair (see below the table).**

| Experiment | Paradigm | Pretrained | Accuracy | Median IoU | Median angle err | Params |
|---|---|---|---:|---:|---:|---:|
| GlobalReg_ResNet18 (control) | global 6-vec | yes | **0.690** | 0.417 | 8.0° | 11.2M |
| ResNet18-FCN | per-pixel maps | yes | 0.420 | 0.251 | 8.5° | 11.3M |
| GRConvNet-lite | per-pixel maps | no | 0.000 | 0.000 | 21.9° | 1.8M |
| GGCNN-v2 | per-pixel maps | no | 0.000 | 0.000 | 40.6° | 119K |
| *P4 tuned champion (ref)* | global 6-vec | yes | *0.780* | *0.445* | *5.6°* | *11.2M* |

ResNet18-FCN starts from the same pretrained backbone as the global regressor. It scored **0.420 and the global one 0.690**. **Later correction:** this test was not fair. `decode_grasp_map` draws every per-pixel grasp 62.5 px tall in the photo, and the labels are about 24 px. The global model picks its own height. The epochs, learning rate and weight decay were different too (30, 1e-3 and 1e-4 against 35, 1.2e-3 and 2.61e-4). Published per-pixel networks do much better on Cornell (GR-ConvNet 0.966, Zhang & Sun 0.978, both object-wise). I have not scored mine again yet.

GG-CNN rescue test: the identical Phase-2 `GGCNNTiny` that scored 0.0, now on 4× data (785) + proper multi-grasp targets, still scores **0.000**. So the Phase-2 zero was not just data starvation. I do not know the cause yet. The GG-CNN paper mentions no pretraining, so missing pretraining does not explain it.

**Ablation (Δ vs the corresponding full model):**

| Lever removed | Accuracy | Δ |
|---|---:|---:|
| ResNet18-FCN: ImageNet pretraining | 0.190 | **−0.230** |
| GGCNN-v2: multi-grasp targets (→ single blob) | 0.040 | +0.040 |
| GRConvNet-lite: skip connection | 0.060 | +0.060 |

ImageNet weights helped in the one test that isolates them (0.420 with, 0.190 without). Multi-grasp targets and the skip connection did not help. Both runs scored a little higher without them (four and six photos).

Failure decomposition (wrong/100): ResNet18-FCN={'angle_ok_iou_low': 39, 'iou_ok_angle_wrong': 8, 'both_wrong': 11}, global control={'angle_ok_iou_low': 8, 'iou_ok_angle_wrong': 9, 'both_wrong': 14}. The per-pixel model has 39 misses with the right angle and too little overlap, against 8 for the global one. The wrong box height explains part of that.

GT-roundtrip output-resolution ceiling: 56²→0.90, 112²→0.99, 218²→1.00 (justifies the 112² map resolution; not the binding constraint). The median IoU of those perfect maps is only 0.393, 0.441 and 0.459, because of the wrong box height.

**Frontier-LLM head-to-head** (n=40 random folder-03 sample, same indices for all; grasp scored by the identical Jiang metric):

| Model | Accuracy | Median IoU | Parse rate | Latency/img | Est. cost/1k |
|---|---:|---:|---:|---:|---:|
| Custom: Global ResNet18 | 0.75 | 0.395 | 1.00 | 0.017 s | $0.00 |
| codex / gpt-5.5 | 0.75 | 0.419 | 1.00 | 41.0 s | $50.00 |
| Custom: ResNet18-FCN | 0.50 | 0.271 | 1.00 | 0.029 s | $0.00 |
| claude / opus | 0.25 | 0.000 | 1.00 | 16.6 s | $22.50 |
| claude / haiku | 0.15 | 0.000 | 1.00 | 18.1 s | $1.50 |

GPT-5.5 *ties* the custom CNN on grasp accuracy (0.75) and even edges it on median IoU (0.419 vs 0.395). But it is ~2,400× slower and costs far more (I estimate about $50 per 1,000 calls, against almost nothing). The CNN here is the Phase 5 control. The Phase 4 model that ships gets 28 of the same 40 right (0.70). Claude Opus scored 0.25, but part of that is my test. On 15 of the 40 photos it seems to answer as if the photo were half the size. The prompt asks for counterclockwise angles and the scorer reads them as clockwise, and that can change GPT-5.5's score too. Neither fault explains Haiku's 0.15. I have not scored the answers again yet. Latency includes CLI startup overhead; the cost math reflects equivalent direct-API usage. (Custom n=40 subset numbers run above the full-folder-03 figures, 0.75 vs 0.69 / 0.50 vs 0.42, due to sampling variance on the 40-image subset.)
