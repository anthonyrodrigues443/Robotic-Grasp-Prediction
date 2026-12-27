# Model Card — Cornell Grasp Champion (`P4_tuned_champion.pt`)

A single-shot oriented grasp-rectangle regressor for parallel-jaw robotic
grasping, trained and evaluated on the Cornell Grasping Dataset.

## Model details

| | |
|---|---|
| **Architecture** | ImageNet-pretrained ResNet-18 backbone + dropout(0.3) + linear regression head |
| **Output** | 6-vector `(cx, cy, w, h, sin2θ, cos2θ)` in a resized 224×224 frame, decoded to an oriented rectangle in the canonical 640×480 Cornell frame |
| **Parameters** | 11,179,590 (~45 MB fp32) |
| **Input** | RGB image, resized to 224×224, ImageNet-normalised. The model was trained with depth in the blue channel, so this does not match its training input (see Evaluation) |
| **Angle encoding** | Doubled-angle `(sin2θ, cos2θ)` — handles a grasp's 180° symmetry with no wrap-around discontinuity at ±90° |
| **Framework** | PyTorch (`torch>=2.4`, `torchvision>=0.19`) |
| **Checkpoint** | `models/P4_tuned_champion.pt` (plain `state_dict`). Not published yet |
| **License (code)** | research/portfolio use |

## Intended use

- **Primary:** predict one high-quality parallel-jaw grasp (placement, jaw
  width, orientation) for a single, roughly-centered tabletop object from an
  RGB image — the Cornell single-object setting.
- **Out of scope:** cluttered multi-object scenes, suction/multi-finger
  grippers, 6-DoF grasping, or deployment on a physical robot without a
  depth/force-feedback safety layer. The model predicts one grasp per image and
  has no notion of collision or reachability.

## Training data

- **Dataset:** Cornell Grasping Dataset, folders 01–10 (885 images, downloaded
  via the Wayback Machine — the official `pr.cs.cornell.edu` URL has 404'd since
  2025). One supervised example per image.
- **Split:** *object-wise*. Folder **03** (n=100) is held out as the test set.
  None of its photos are used in training (785 train images). The split goes by folder
  number. By Cornell's object list ([public copy](https://github.com/adewan-ai/ObjectGrasping/blob/master/processedData/z.txt)),
  one object sits on both sides: a large spoon, in 1 of the 100 test photos.
- **Augmentation:** random rotation ±30° (image + grasp co-transformed),
  horizontal flip, and a **multi-positive "closest-GT" loss** (each prediction
  is supervised against whichever of the image's valid grasps it is nearest to,
  rather than a single hand-picked target). **Known bugs:** the depth map in the blue
  channel was not rotated or flipped with the photo. And with rotation on, the labels are
  measured in the squeezed 224×224 photo and never stretched back. So even a perfect
  answer comes out with the wrong shape, and up to 8° off.

## Training procedure

Optuna-selected hyperparameters (Phase 4), retrained on the full 785-image
train split for 40 epochs:

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW, cosine-annealed LR |
| Learning rate | 1.197e-3 |
| Weight decay | 2.607e-4 |
| Rotation aug | ±30° |
| Batch size | 16 |
| Epochs | 40 |
| Loss | 6-vec MSE (multi-positive closest-GT) |

`python src/train.py --evaluate` trains with these settings on plain RGB. There is no
saved full run of it yet, so I do not know its score.

## Evaluation

**Metric:** Jiang et al. 2011 rectangle metric — a prediction is correct iff
some ground-truth positive grasp has **IoU > 0.25 AND angle error < 30°**.

Verified from the saved artifact via `python src/evaluate.py` (identical under
the research harness `trainer.evaluate` and on both CPU and MPS). Both give the model
plain RGB. The checkpoint is not published yet, so nobody else can check this:

| Metric | Value (folder-03 test, n=100) |
|---|---|
| **Jiang accuracy** | **0.770** |
| Median IoU | 0.396 |
| Median angle error | 5.5° |

> The Phase 4 notebook gave the model depth in the blue channel, the way it was trained.
> It got **0.780**, with a median IoU of 0.445. The app gives it plain RGB, and it gets
> **0.770**. The weights are the same. I have not retrained it on plain RGB yet. 0.770 is
> what ships, so that is the number I report.

### Versus published Cornell baselines (object-wise)

| Model | Accuracy |
|---|---|
| Lenz et al. 2014 | 0.756 |
| **This model** | **0.770** |
| Redmon & Angelova 2015, same kind of model | 0.849 |
| Redmon & Angelova 2015, MultiGrasp (their best) | 0.871 |
| Zhang & Sun 2023 | 0.978 |

About level with Lenz 2014. This score comes from one held-out folder of 100
photos, and theirs is a five-fold average. So the 1.4 point gap means nothing. The
model is ~7.9 pp under Redmon 2015. My 0.770 is not a ceiling for global regressors.
Redmon's 0.849 comes from one. With depth in the input the gap is ~6.9 pp. I do not know
yet what causes the rest.

### Inference latency (steady-state, warmup excluded)

| Device | ms/image | images/sec |
|---|---:|---:|
| Apple MPS | 7.1 | 141 |
| CPU (single image) | 327.7 | 3 |

At ~7 ms on MPS the model is ~**5,800× faster** than a frontier-LLM grasp call
(GPT-5.5 ≈ 41 s/image in the Phase-5 head-to-head) at zero marginal cost.

## Confidence semantics

The regression head emits no class probability. The `confidence` field exposed
by `src/predict.py` is a **heuristic**: the L2 norm of the predicted
`(sin2θ, cos2θ)` pair. A confident model drives that pair onto the unit circle;
a norm well below 1 means the orientation output is being pulled toward the
origin. Treat it as a *relative* sanity signal, **not** a calibrated probability.

## Limitations and ethical considerations

- **One grasp, one object.** No clutter handling, no collision/reachability
  reasoning, no multi-grasp output.
- **Domain shift.** Trained on Cornell's lab tabletop with a top-down-ish RGB
  view. Lighting, camera angle, or object classes far from Cornell will degrade
  accuracy silently — there is no out-of-distribution detector.
- **Safety.** Not validated on hardware. Any physical deployment must add force
  feedback and a human-in-the-loop / e-stop layer; a wrong grasp can damage the
  object or gripper.
- **No depth at inference.** The app gives the model plain RGB. Transparent and
  low-texture objects are a likely weak spot. I do not know yet if depth would help. My
  depth tests in Phases 3 and 4 were not fair, because the depth map was not flipped or
  turned with the photo.
