# Phase 4: Hyperparameter Tuning + Error Analysis — Robotic Grasp Prediction
**Date:** 2026-05-28
**Session:** 4 of 7

## Objective
Four pre-registered questions, all measured on the **Jiang rectangle metric** (a grasp is correct iff some GT positive has IoU > 0.25 **AND** angle error < 30°), object-wise unless noted:

1. **Can an Optuna sweep on the Phase-3 E3.5 stack close the 8-pp gap to Redmon 2015 (0.849)?** Search `lr, weight_decay, rotation_deg, batch_size` — but tune on a **held-out validation folder (07)**, never on the test folder (03), then score the winner on test exactly once.
2. **Depth-as-blue HURT in Phase 3 (−2 pp). Was the depth signal real but masked by destroying the blue colour channel?** Test depth as a genuine **4th input channel** (conv1 re-initialised, RGB kept intact).
3. **How does the model do on the easier image-wise split** vs published image-wise numbers?
4. **Where do the residual errors live**, and did tuning shift Phase 3's dominant "angle-ok / IoU-too-low" localisation cluster?

## Research & References
1. **Lenz, Lee & Saxena (2015), *Deep Learning for Detecting Robotic Grasps* (IJRR)**: the canonical Cornell baselines, object-wise 0.756 and image-wise 0.739. Their image-wise number is the bar our Phase-4 image-wise run targets.
2. **Redmon & Angelova (2015), *Real-Time Grasp Detection Using CNNs*** — object-wise 0.849, image-wise 0.844; the 8-pp gap this session tried to close. They use a direct regression head like ours, so it is the fair "same-paradigm" target. They also put depth in the blue channel. That is the "depth-as-a-colour-channel" trick we stress-tested.
3. **Akiba et al. (2019), *Optuna: A Next-generation Hyperparameter Optimization Framework*** — TPE sampler + median pruning; we used TPESampler(seed=42) with a fixed-budget proxy objective, the standard cheap-search pattern.
4. **Internal carry-over:** our own AI-Agent-Failure-Predictor Phase 4 finding ("60 Optuna trials could not beat the untuned baseline — the ceiling is in the data, not the hyperparameters") set the prior that tuning a saturated model rarely moves the needle. It held again here.

How research influenced the experiments: Redmon's depth-as-channel trick is *why* Phase 3 tried depth-as-blue and *why* we now isolate the channel-placement variable. Redmon's same-paradigm 0.849 is the honest target for a regression head. The internal prior framed Q1 as "expect a small gain at best."

## Dataset
| Metric | Value |
|--------|-------|
| Source | Cornell Grasping Dataset (folders 01–10, 885 images) |
| TEST (held out) | folder 03, n=100 (identical to Phase 2/3) |
| VAL (Optuna objective) | folder 07, n=100 |
| SEARCH-TRAIN | folders 01,02,04,05,06,08,09,10 — n=685 |
| FULL-TRAIN (final retrain) | everything except 03 — n=785 |
| Target | 6-vec (cx, cy, w, h, sin2θ, cos2θ) regression |
| Primary metric | Jiang IoU>0.25 ∧ angle<30° |

**Methodology note:** holding folder 07 out *object-wise* (not a random row split) keeps the validation signal generalising the same way the test signal does. The Optuna objective never sees folder 03. The final gain is one photo (0.770 to 0.780), which could be chance.

## Experiments

### Experiment 4.1: Optuna sweep on the E3.5 stack (val = folder 07)
**Hypothesis:** a tuned `lr/wd/rotation/batch` config closes a meaningful chunk of the 8-pp gap.
**Method:** TPESampler(seed=42), 15-epoch proxy train on SEARCH-TRAIN (685), objective = VAL Jiang accuracy. E3.5 stack fixed (depth-as-blue + multi-positive ON). Hard 2400 s wall-clock guard → **11 trials completed** in 44.7 min.
**Result:** best config `lr=1.20e-3, weight_decay=2.61e-4, rotation_deg=30, batch_size=16` at **val_acc=0.94**. Worst trial 0.66 (lr=3.7e-4 + bs=32 → underfit at 15 epochs); a too-high lr (2.3e-3) also dropped to 0.79.

Hyperparameter importance (MeanDecreaseImpurity):

| Param | Importance |
|---|---:|
| **weight_decay** | **0.419** |
| **lr** | **0.373** |
| rotation_deg | 0.109 |
| batch_size | 0.099 |

**Interpretation:** regularisation + learning rate dominate (~0.79 combined); rotation degree and batch size barely matter. Note the absolute VAL numbers (0.83–0.94) run far above test (0.78): **folder 07 is simply an easier object set than folder 03**, so VAL is useful only for *ranking* configs, not as an accuracy estimate.

### Experiment 4.2: Tuned champion — retrain on full 785, evaluate on TEST
**Hypothesis (a-priori):** the best config at 40 epochs beats E3.5's 0.770.
**Method:** retrain best config on FULL-TRAIN (785, incl. folder 07) at 40 epochs (champion, fixed before any test eval) and 25 epochs (ablation). Evaluate on TEST folder 03 once.
**Result:**

| Run | Test acc | Median IoU | Median angle err | Train time |
|---|---:|---:|---:|---:|
| **P4 tuned (40 ep) — champion** | **0.780** | 0.445 | 5.6° | 813 s |
| P4 tuned (25 ep) — ablation | 0.750 | 0.404 | 5.6° | 492 s |

**Interpretation:** tuning delivers **+0.010 (0.770 → 0.780)** — a new project best, but the 8-pp gap to Redmon only shrinks to **6.9 pp**. The 25-epoch ablation (0.750) lands *below* Phase-3's 20-epoch E3.5 (0.770) at the *same* tuned hyperparameters, so the longer 40-epoch schedule is doing as much work as the tuned knobs. **Q1 answer: NO.** This sweep did not close the gap. That does not make 0.78 a ceiling for this kind of model. Redmon's 0.849 comes from a global regressor too. Tuning has stalled like this before (same lesson as AI-Agent-Failure-Predictor Phase 4).

### Experiment 4.3: Depth as a genuine 4th channel (the Phase-3 hypothesis test)
**Hypothesis:** depth-as-blue hurt only because it destroyed the blue colour channel; depth as a 4th channel (RGB intact) should land ≥ 0.730 (E3.1, no depth) and confirm the signal is real.
**Method:** ResNet-18 with conv1 re-initialised to 4 inputs (RGB filters copied from ImageNet, depth filter seeded from the mean RGB filter). Apples-to-apples config vs E3.1/E3.3: no rotation, single-positive, 20 ep, lr=1e-3, wd=1e-4, bs=32. Plus a 4-ch all-knobs variant.
**Result:**

| Run | depth | blue kept? | Test acc |
|---|---|---|---:|
| E3.1 (Phase 3) | none | — | 0.730 |
| E3.3 (Phase 3) | depth→blue | no | 0.710 |
| **P4 4-ch (clean)** | depth = ch4 | **yes** | **0.700** |
| P4 4-ch (all-knobs) | depth = ch4 + rot + multipos | yes | 0.610 |

**Interpretation:** Depth as a 4th channel (0.700) scored lower than no depth (0.730) and depth in blue (0.710). I first read that as proof that depth does not help. **Later correction:** this test was not fair, so it proves nothing. My code flips the photo and its labels, and in the all-knobs run it also turns them. It leaves the depth map as it was. So in about half the training photos the depth map was mirrored and did not match the photo. The clean runs are also at most three photos apart. **Q2 answer: not known yet.** I have not run it again.

### Experiment 4.4: Image-wise split (published-benchmark comparison)
**Method:** E3.5 config, random 80/20 image-wise split (seed=42), 20 ep. train=708, test=177.
**Result:** **0.757** (median IoU 0.391). That is about level with **Lenz 2014 image-wise (0.739)** and below Redmon image-wise (0.844).
**Interpretation:** My object-wise score (0.780, tuned) is a little higher than my image-wise score (0.757). Most published methods go the other way. In Table 2 of [the 2023 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10057080/), eight of the nine methods with both scores do better image-wise. Lenz is the exception (0.756 object-wise, 0.739 image-wise). My two numbers come from different test photos (100 from folder 03, 177 from all folders) and different training settings, so they are not directly comparable. The image-wise figure exists only to sit next to the published image-wise leaderboard, where it is about level with Lenz.

## Head-to-Head Comparison (object-wise leaderboard after Phase 4)
| Rank | Model | Acc | Median IoU | Notes |
|---:|---|---:|---:|---|
| 1 | *Zhang & Sun 2023 (ref)* | *0.978* | — | published |
| 2 | *Redmon 2015 (ref)* | *0.849* | — | same paradigm; the gap |
| 3 | **P4 tuned (40 ep) — new champion** | **0.780** | 0.445 | Optuna: wd=2.6e-4, lr=1.2e-3, rot=30, bs=16 |
| 4 | E3.5 all-knobs (Phase-3 champ) | 0.770 | 0.404 | rot+depth-blue+multipos |
| 5 | *Lenz 2014 (ref)* | *0.756* | — | published |
| 6 | E3.1 full-data control | 0.730 | — | no depth, no rot |
| 7 | E3.3 depth-as-blue | 0.710 | — | blue replaced |
| 8 | P4 4-ch depth (clean) | 0.700 | 0.402 | depth=ch4, RGB kept |
| 9 | P4 4-ch depth (all-knobs) | 0.610 | 0.324 | depth=ch4 + rot + multipos |
| — | Phase-2 M2 (200-img) | 0.550 | — | data-starved ceiling |

## Key Findings
1. **Tuning is near-saturated: +1 pp (0.770 → 0.780), gap to Redmon still 6.9 pp.** Eleven Optuna trials on a clean held-out fold gain one photo, which could be chance. The third tuning-ceiling result in this portfolio — when the model is data/paradigm-limited, hyperparameters are not the lever.
2. **I do not know yet if depth helps.** The 4-channel run scored 0.700, against 0.730 without depth and 0.710 with depth in blue. That test was not fair, because the depth map was not flipped or turned with the photo (see 4.3).
3. **weight_decay > lr ≫ rotation, batch.** Regularisation + lr explain ~79 % of config variance; the augmentation/batch knobs Phase 3 obsessed over barely register. Consistent with the project-wide "regularisation is the real lever" theme.
4. **Tuning traded one kind of miss for another.** Misses with the right angle but too little overlap fell from 14 to 10. Misses with enough overlap but the wrong angle rose from 3 to 6. The net gain is one photo.
5. **Image-wise is about level with Lenz 2014 (0.757 vs 0.739).** So is object-wise (0.780 vs 0.756). Each of our scores comes from one test split, and theirs are five-fold averages. Gaps this small mean nothing.

## Frontier / Published Model Comparison
| Protocol | Our best | Lenz 2014 | Redmon 2015 | Zhang & Sun 2023 | Verdict |
|---|---:|---:|---:|---:|---|
| Object-wise | **0.780** | 0.756 | 0.849 | 0.978 | about level with Lenz; 6.9 pp under Redmon |
| Image-wise | 0.757 | 0.739 | 0.844 | 0.994 | about level with Lenz; under Redmon |

## Error Analysis
Failure decomposition on the 100-image test fold (counts of wrong predictions):

| Bucket | E3.5 (0.770) | Tuned (0.780) |
|---|---:|---:|
| angle-ok / IoU-too-low (localisation) | 14 | **10** |
| IoU-ok / angle-wrong | 3 | 6 |
| both wrong | 6 | 6 |

- Of the 22 misses, 16 had too little overlap and 12 had the wrong angle (6 had both). Both matter.
- Global-regression heads (predict one 6-vec for the whole image) appear to saturate around 0.78 on Cornell object-wise. Closing to Redmon's 0.849 likely needs a **different paradigm** — a per-pixel / anchor-based detector (GG-CNN / GR-ConvNet style) that proposes localised grasps rather than regressing a single global box. That is the clear Phase-5 lever, not more tuning of the regressor. **Later correction:** Redmon's 0.849 also comes from a global regressor, so 0.78 is not a ceiling for that kind of model. Phase 5 tried the per-pixel idea, but that test was not fair (see 5.3 in the Phase 5 report).

## Next Steps
- **Phase 5 (Fri):** switch paradigm to attack the localisation ceiling — a fully-convolutional per-pixel grasp-quality head (GG-CNN / GR-ConvNet) on the full 785-image set, which natively predicts *where* to grasp instead of regressing one global box. Ablate it against the tuned regressor on the same folder-03 test. Optionally add the frontier-LLM head-to-head: send RGB-with-overlaid-grid descriptions (or the depth-popped image) to Claude/Codex and ask for a grasp rectangle, comparing Jiang accuracy + latency + cost against the 0.780 regressor (expected headline: a 45 MB CNN at ~28 ms/image beats a multi-second LLM call on a spatial-precision task).
- Drop depth from the production model. **Later correction:** the app and `src/train.py` use plain RGB, but the saved model had been trained with depth in the blue channel. See 6.1 in the Phase 6 report.

## References Used Today
- [1] Lenz, Lee, Saxena (2015). *Deep Learning for Detecting Robotic Grasps.* IJRR. (object-wise 0.756 / image-wise 0.739.)
- [2] Redmon, Angelova (2015). *Real-Time Grasp Detection Using Convolutional Neural Networks.* ICRA. (object-wise 0.849 / image-wise 0.844; depth-as-channel trick.)
- [3] Akiba et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD.
- [4] Internal: AI-Agent-Failure-Predictor Phase-4 report — tuning-ceiling prior.

## Code Changes
- `src/dataset_phase4.py` (new) — `CornellGraspDatasetP4`, a thin `CornellGraspDatasetP3` subclass adding `use_depth_4ch` (depth as a 4th channel, RGB kept; same cached/un-rotated depth path as the Phase-3 depth-blue trick so the only changed variable is channel placement).
- `src/models_phase4.py` (new) — `ResNet18Regressor4ch`: conv1 re-initialised to 4 inputs (ImageNet RGB filters copied, depth filter seeded from mean RGB filter).
- `notebooks/phase4_tuning_error_analysis.ipynb` (new, 33 cells, 0 errors, 0 fake display-only cells) — all training/Optuna/eval inline; Optuna sweep, tuned-champion retrain, 4-channel test, image-wise retrain, failure decomposition, leaderboard, persistence.
- `results/metrics.json` — appended `phase_4` block (phases 1–3 preserved).
- `results/EXPERIMENT_LOG.md` — Phase-4 section appended.
- `results/phase4_*` — `optuna_trials.csv`, `best_config.json`, `optuna_search.png`, `leaderboard.{csv,png}`, `failure_decomposition.{csv,png}`, `training_curves.png`, `champion_qualitative.png`, `headline_summary.json`.
- `models/P4_tuned_champion.pt` (44.8 MB, gitignored) — new object-wise champion (0.780).
