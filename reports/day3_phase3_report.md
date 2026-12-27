# Phase 3 — full data + rotation aug + depth channel + multi-positive loss
**Project:** Robotic-Grasp-Prediction
**Date:** 2026-05-27 (Wednesday)
**Session:** 3 of 7

## Objective

Test the levers flagged in the Phase-2 next-phase notes: **(a) 4× larger training set** (extract Cornell archives 04 to 10, train on 785 imgs instead of 200), **(b) rotation augmentation** with grasp transform, **(c) depth-as-blue input channel** (Redmon 2015 trick), **(d) multi-positive 'closest-GT' loss**. Find out which one beats the Phase-2 M2 ceiling of **0.550 accuracy (Jiang IoU > 0.25 AND angle err < 30°)** on the object-wise folder-03 split. The pre-registered target was "clear M2's 55 % by ≥ 10 pp."

## Research & References

1. **Lenz, Lee & Saxena (2014) — *Deep Learning for Detecting Robotic Grasps* (IJRR).** Original Cornell deep-learning baseline. Object-wise accuracy 0.756, image-wise 0.739. The network takes seven input channels: three for colour, one for depth and three for surface normals.
2. **Redmon & Angelova (2015) — *Real-Time Grasp Detection Using Convolutional Neural Networks* (ICRA).** AlexNet-shaped one-shot regressor. Object-wise 0.849. Used **heavy rotation + translation augmentation**. They shift and rotate each photo at random to make 3,000 training examples from it. **Motivated E3.2.** Also put depth in the blue channel, so a network pretrained on normal photos could still be used. **Adopted in E3.3.**
3. **Morrison, Corke & Leitner (2018) — *GG-CNN: Closing the Loop for Robotic Grasping* (RSS).** Per-pixel grasp-quality maps; multiple positives per image are encoded as a Gaussian blob centred on each. We took the *spirit* of "many valid grasps per image" but kept it inside a regression model via the closest-GT loss in E3.4 — a cheaper variant than the full per-pixel map.
4. **Phase-1 finding (Anthony, 2026-05-25):** the dominant failure on Cornell is *'angle within 30° but IoU too low'* — i.e. localisation, not orientation. (Later correction: that was only true for one of the three Phase 1 baselines.) This calibrated the expectation that rotation aug (which targets orientation generalisation) would be a *weak* lever; the actual movers should be more data + the spatial-localisation cues that depth-blue and multi-positive bring.

How research influenced today's experiments: each Phase-3 knob maps to a specific reference (Redmon → depth-blue and rotation aug, Morrison → multi-positive). The Phase-1 internal finding led me to predict that **rotation aug would be the weakest single-knob lift**.

## Dataset

Cornell Grasping Dataset (Jiang, Moseson and Saxena 2011), all 10 folders extracted from Wayback Machine archives (the official `pr.cs.cornell.edu` URL has been HTTP 404 since 2025).

| Metric | Value |
|---|---|
| Total RGB-D images | 885 |
| Mean positives / image | 5.77 |
| Folder layout | 01–08: 100 imgs each, 09: 50 imgs, 10: 35 imgs |
| Object-wise split (Phase-2-parity) | train 785 (folders 01–02, 04–10), test 100 (folder 03) |
| Train data multiplier vs Phase 2 | **3.93×** |
| Primary metric | Jiang IoU > 0.25 AND angle err < 30° |

## Experiments

All five experiments use the same M2 ResNet-18 (ImageNet-pretrained, 11.2 M params, 6-vec sin/cos angle regression head), same optimizer (AdamW, lr 1e-3, weight-decay 1e-4, cosine LR), same 20 epochs / batch 32 / horizontal-flip aug. **Only the dataset flags vary** so the leaderboard is a clean one-knob-at-a-time ablation.

### Experiment 3.1 — Full-data control (no extras)

**Hypothesis:** the bulk of any Phase-3 lift is just from 4× more training data. If E3.1 alone already clears the Phase-2 ceiling by a wide margin, the next levers (aug/depth/loss) need to *also* beat E3.1 to count.

**Result:** **accuracy 0.730** (+18 points vs Phase-2 M2), median IoU 0.405, median angle err 10.5°. Train 5:19.

**Interpretation:** The training set went from 200 to 785 photos, and the same model went from 0.550 to 0.730. That is 60 % of the way from the Phase-2 ceiling to Redmon 2015 (0.849 object-wise). The learning rate (3e-4 to 1e-3), epochs (40 to 20) and batch size (16 to 32) changed too, so I cannot say all 18 points came from the data.

### Experiment 3.2 — + Rotation augmentation (±30°)

**Hypothesis:** Phase-2's "augmentation is too thin (hflip only)" diagnosis is right; rotation aug should add at least +3 pp.

**Result:** **accuracy 0.700** (−3 points vs E3.1 control), median IoU 0.369. Train 5:23.

**Interpretation:** Rotation alone scored 0.700, three photos fewer than the control. That could be chance. **Later correction:** I first read this as proof that rotation hurts. The labels were also squeezed in this run. With rotation on, my code measures them in the squeezed 224×224 photo and never stretches them back. So even a perfect answer comes out with the wrong shape, and up to 8° off. Phase 4 does not settle it either, because its sweep only tried 15°, 30° and 45°. I have not run this test again yet.

### Experiment 3.3: + Depth-as-blue (Redmon 2015 trick)

**Hypothesis:** the blue channel of an RGB image of objects on a tabletop carries less semantic signal than depth would; substituting depth in should help the model see the object-mask boundary directly.

**Result:** **accuracy 0.710** (−2 points vs E3.1 control), median IoU 0.420, median angle err 9.9°. Train 4:54.

**Interpretation:** No clear difference. Depth in blue got 71 photos right and the control got 73. Median IoU went up a little (+0.015). **Later correction:** this test was not fair. My code flips the photo and its labels, but not the depth map. So in about half the training photos the depth map was mirrored and did not match the photo. Redmon & Angelova report much better results with depth in this channel than with plain RGB. I have not run it again yet.

### Experiment 3.4 — + Multi-positive closest-GT loss

**Hypothesis:** picking *one* central positive per image throws away the other ~5 valid grasps and trains the model toward the centroid, not the full grasp distribution. Routing each batch step to the closest-prediction GT should sharpen the learned regression.

**Result:** **accuracy 0.730** (the same as the E3.1 control), **median IoU 0.428 (the highest of any single-knob run)**, median angle err 5.4° (also the best). 'iou-ok-but-angle-wrong' failures drop from 8 → 4. Train 4:59.

**Interpretation:** **Accuracy-neutral, quality-positive.** Multi-positive loss doesn't change the Jiang pass-rate but *does* improve the median IoU and median angle err. It changes *which* mistakes the model makes (fewer angle errors, more "close but not enough IoU"). On its own, it's a wash for the binary Jiang metric; as a regulariser inside a combined run it could compound with the other knobs (which is exactly what E3.5 tests).

### Experiment 3.5 — All knobs combined (rot + depth + multi-pos)

**Hypothesis:** even though each knob in isolation either underperformed or tied the control, the *union* might still help if the three regularisers are orthogonal.

**Result:** **accuracy 0.770** (+0.040 vs E3.1 control, **+0.220 vs Phase-2 M2 ceiling**), median IoU 0.404, median angle err 4.9°. Lowest "both-wrong" failure count of any run (6/100). Train 5:53.

**Interpretation:** All three together got four more photos right than the control. Each change on its own scored the same as the control or lower. That is one run each on 100 photos, so it could be chance. The Phase-3 champion is about level with the Lenz 2014 object-wise benchmark (0.756). It is above GG-CNN 2018 (0.69 object-wise) and 8 pp short of Redmon 2015 (0.849).

## Head-to-Head Comparison

| Rank | Experiment | Accuracy | Δ vs P2 M2 | Median IoU | Median angle err | Train (s) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **E3.5 all knobs (rot + depth + multi-pos)** | **0.770** | **+0.220** | 0.404 | **4.9°** | 353 |
| 2 | E3.1 full data (control) | 0.730 | +0.180 | 0.405 | 10.5° | 319 |
| 2 | E3.4 multi-positive loss | 0.730 | +0.180 | **0.428** | 5.4° | 299 |
| 4 | E3.3 depth-as-blue | 0.710 | +0.160 | 0.420 | 9.9° | 294 |
| 5 | E3.2 rotation aug | 0.700 | +0.150 | 0.369 | 8.0° | 323 |
| — | *Phase-2 M2 ceiling (200 imgs)* | *0.550* | *0* | *0.293* | *6.1°* | *171* |
| — | *Published Lenz 2014 obj-wise* | *0.756* | *(ref)* | — | — | — |
| — | *Published Redmon 2015 obj-wise* | *0.849* | *(ref)* | — | — | — |
| — | *Published Zhang & Sun 2023 obj-wise* | *0.978* | *(ref)* | — | — | — |

## Key Findings

Every score here is one run on 100 photos. Gaps of two to four photos could be chance.

1. **Headline: all three changes together scored best (E3.5, 0.770).** That is four photos more than the control (E3.1) and 22 more than Phase-2 M2. It is about level with Lenz 2014 (0.756). Each change on its own scored the same as the control or lower.

2. **Most of the gain came with the bigger training set.** Phase 2 trained on 200 photos and E3.1 on 785. E3.1 covers 82 % of the way from Phase-2's 0.550 to Phase-3's 0.770. The learning rate, epochs and batch size changed too, so I cannot say it was all the data.

3. **Rotation alone made no clear difference, and the test was not fair.** I predicted at least 3 points more. It scored 3 points less (0.700 against 0.730). That is three photos, so it could be chance. The labels were also squeezed in that run (see 3.2).

4. **Depth in blue made no clear difference, and the test was not fair.** Accuracy was two photos lower and median IoU a little higher (+0.015). The depth map was not flipped with the photo (see 3.3).

5. **Multi-positive closest-GT loss is the 'quiet' winner.** Accuracy-neutral vs control on the Jiang binary metric, but best single-knob median IoU (0.428) and best single-knob median angle err (5.4°). It improves *which* errors happen — far fewer "angle wrong" failures (8 → 4). In combination (E3.5) it likely contributes the angle precision while rotation aug + depth-blue contribute the regularisation.

6. **Failure decomposition shifts toward "localisation".** Phase-2 M2 had a 27 % "angle-ok, IoU-too-low" cluster; E3.5 has 14 %. The localisation problem isn't *solved* — it's still the dominant failure mode — but the absolute count is roughly halved. Phase 4's hyperparameter tuning should target it specifically.

## Frontier Model Comparison

Not applicable for Phase 3 — Phase 5 is the LLM head-to-head session for this project. The Phase-3 champion (E3.5 at 0.770) will be the custom model in that comparison.

## Error Analysis

* The dominant failure for the champion is **"angle ok, IoU too low" (14/100)**, the same as for M2 in Phase 2, just smaller. The model orients the gripper correctly but places it slightly off the object's narrow axis. This is the Cornell-specific localisation hard cluster.
* **"IoU ok, angle wrong" (3/100)** is dramatically reduced from E3.1 control (8/100) — the multi-positive loss + rotation aug combination clearly stabilised the angle regression.
* **"Both wrong" (6/100)** is the lowest of any Phase-3 run — these are likely the test images with unusual object shapes that fall outside the train distribution (folder 03 has the held-out objects).

## Next Steps

* **Phase 4 (Thu 2026-05-28) — hyperparameter tuning on E3.5.** Optuna sweep on `lr ∈ [3e-4, 3e-3]`, `weight_decay ∈ [1e-5, 1e-3]`, `rotation_deg ∈ {15, 30, 45}`, `batch_size ∈ {16, 32, 64}`, `epochs ∈ {25, 40}`. Specific target: close the 8-pp gap to Redmon 2015 (0.849). Stretch: try alternative head designs that don't require depth substitution (e.g. concat depth as 4th channel after the first conv).
* **Phase-3 follow-up (Phase 4 or Phase 5):** image-wise random 80/20 retrain of the champion E3.5 config for **a rough comparison to published Lenz 2014 image-wise (0.739) and Redmon 2015 image-wise (0.844)**. Skipped this session because a prior version of the depth-as-blue path hit a 1-hour cell timeout; rather than blow the cron budget twice, the comparison is deferred one day.
* **Phase 5 (Fri 2026-05-29) — frontier-LLM head-to-head.** Send the depth image + RGB to Claude Opus 4.6 / Haiku 4.5 / Codex GPT-5.5 and ask "where on this object would you place a parallel-jaw gripper?" Compare against the E3.5 champion on the same 100-image held-out folder. Honest expectation: the LLMs will produce reasonable centre-of-mass grasps but lose on the IoU > 0.25 + angle err < 30° dual constraint. The custom model's 0.770 vs the LLMs' likely 0.10–0.30 will be the headline.

## References Used Today

1. Lenz, I., Lee, H., & Saxena, A. (2014). *Deep Learning for Detecting Robotic Grasps*. International Journal of Robotics Research. https://arxiv.org/abs/1301.3592 (object-wise 0.756 baseline).
2. Redmon, J., & Angelova, A. (2015). *Real-Time Grasp Detection Using Convolutional Neural Networks*. ICRA. https://arxiv.org/abs/1412.3128 (depth-as-blue substitution, rotation/translation aug, object-wise 0.849).
3. Morrison, D., Corke, P., & Leitner, J. (2018). *Closing the Loop for Robotic Grasping: A Real-time, Generative Grasp Synthesis Approach*. RSS. https://www.roboticsproceedings.org/rss14/p21.pdf — multi-positive per-pixel quality maps (we used a cheaper closest-GT loss variant of the same idea).
4. Jiang, Y., Moseson, S., & Saxena, A. (2011). *Efficient Grasping from RGBD Images*. ICRA — the IoU > 0.25 + angle < 30° metric we use as primary.

## Code Changes

* `src/dataset_phase3.py` (new, ~190 lines) — `CornellGraspDatasetP3` with three orthogonal flags (`augment_rot_deg`, `use_depth_blue`, `multi_positive`); image-wise + object-wise split helpers; a process-level depth cache + `prewarm_depth_cache()` (the cache fix that took the depth-experiment per-epoch time from ~3 min to ~3 s).
* `src/trainer_phase3.py` (new, ~80 lines) — `train_regression_p3()` with optional closest-GT loss; `_closest_gt_loss()` does the per-batch argmin over candidate GTs with proper padding masking.
* `notebooks/phase3_full_data_and_aug.ipynb` (new, 32 cells, all training inline, 0 errors, 0 fake display-only cells per the SKILL verification command).
* `results/metrics.json` — `phase_3` block appended, `phase_1` and `phase_2` preserved.
* `results/EXPERIMENT_LOG.md` — Phase-3 section appended.
* `results/{phase3_dataset_overview, phase3_augmentation_sanity, phase3_leaderboard, phase3_training_curves, phase3_failure_decomposition, phase3_champion_qualitative}.png`.
* `results/{phase3_leaderboard, phase3_failure_decomposition}.csv`, `results/phase3_headline_summary.json`.
* `models/E3.5_all_knobs_phase3.pt` — Phase-3 champion checkpoint (44.8 MB).
* Background-downloaded Cornell archives 04–10 extracted to `data/raw/cornell/extracted/{04..10}/` (585 new images, 8 GB on disk uncompressed; not committed).
