# Robotic Grasp Prediction

From one photo of an object on a table, this model predicts where a robot should grip it and at what angle.

<img src="results/ui_screenshot.png" align="right" width="380" alt="One of the test photos. The green box with red ends is the model's grip. The amber boxes are grips that people labelled.">

**What I built.** A ResNet-18 that looks at the photo and outputs one rectangle: the centre, size and angle of the grip. It starts from ImageNet weights. I trained it on 785 photos from the Cornell Grasping Dataset. The repo also has the training and scoring code, a small Streamlit app and tests.

**What came out.** It scores 0.770 Jiang accuracy on 100 photos it never trained on. So in 77 of them the grip overlaps a labelled one by enough (IoU over 0.25) and the angle is within 30°.

| Model | Jiang accuracy, object-wise |
|---|---:|
| Lenz et al. 2014 | 0.756 |
| **This model** | **0.770** |
| Redmon and Angelova 2015, same kind of model | 0.849 |

It is about level with Lenz and 7.9 points under Redmon and Angelova. My score comes from one test split and theirs are five-fold averages, so the comparison is rough.

**Limits.** Each Cornell photo comes with a depth map, and I trained the model with that depth in the blue channel. The app only sends a plain colour photo. With depth the model scores 0.780. The training code also has two bugs that I have not fixed yet, and the trained model is not published. The full list is in [Known problems](#known-problems).

[Final report](reports/final_report.md) · [Model card](models/model_card.md) · [Experiment log](results/EXPERIMENT_LOG.md) · [How to run it](#setup)

## Key findings

1. **Most of the gain from 0.550 to 0.770 came with more training photos.** The same ResNet-18 scored 0.550 Jiang accuracy with 200 photos and 0.730 with 785. The learning rate, epochs and batch size changed too, so I cannot say all 18 points came from the photos.
2. **Training on the nearest labelled grip about halved the angle error.** Most photos have several labelled grips. At first I trained on one fixed label per photo. Then I trained each prediction on the label nearest to it, and changed nothing else. The median angle error fell from 10.5° to 5.4°. The accuracy stayed at 0.730. My other runs agree. I trained the single-rectangle model ten times on these 785 photos. The five runs with this loss have a median angle error of 4.9° to 5.7°. The five without it have 7.5° to 10.5°. Runs on other photos are less clear. My Phase 2 model (200 photos, one fixed label) had 6.1°, and the 12 runs with this loss on other splits had 5.2° to 7.4°.
3. **The three Phase 3 changes together scored best, but it could be chance.** Rotation, depth in blue and that loss each scored the same as the control (0.730) or lower. Together (E3.5) they scored 0.770, four photos more. That is one run each on 100 photos.
4. **ImageNet weights helped in the one test that isolates them.** Without them my per-pixel model drops from 0.420 to 0.190.
5. **My per-pixel models scored lower than the single-rectangle one, but the test was not fair.** The best one got 0.420 against 0.690. My code draws every per-pixel grasp 62.5 px tall, and the labels are about 24 px. The epochs, learning rate and weight decay were different too. Published per-pixel networks do much better on this dataset (GR-ConvNet 0.966, Zhang & Sun 0.978, both object-wise). I have not scored mine again yet.
6. **GPT-5.5 can find a grasp with no training, but it is slow and costs far more.** On 40 test photos it gets 30 right and the shipped model gets 28. It takes 41 s a photo, and I estimate about $50 per 1,000 calls. My model takes about 7 ms on a Mac GPU and costs almost nothing. Claude Opus scored 0.25, but part of that is my test (see [Known problems](#known-problems)). Claude Haiku scored 0.15. Fixing the test can change GPT-5.5's score too.
7. **I do not know yet if depth helps.** Depth in the blue channel scored 0.710 and depth as a 4th channel 0.700, against 0.730 without depth. Those tests were not fair. My code flips the photo, and in some runs also turns it. It leaves the depth map as it was. So in about half the training photos the depth map was mirrored and did not match the photo. The last panel of [this figure](results/phase3_augmentation_sanity.png) shows the same fault with turning: the photo is turned and the depth is not. I have not run it again yet.

## Research log

| Phase | Day | Title | Notebook | Report |
|------:|:---:|:-----:|:--------:|:------:|
| 1 | Mon 2026-05-25 | Domain research + dataset + 3 baselines | [phase1_baseline.ipynb](notebooks/phase1_baseline.ipynb) | [day1_phase1_report.md](reports/day1_phase1_report.md) |
| 2 | Tue 2026-05-26 | Multi-model experiment (CNN regressor, ResNet, GG-CNN, ViT, …) | [phase2_multi_model.ipynb](notebooks/phase2_multi_model.ipynb) | [day2_phase2_report.md](reports/day2_phase2_report.md) |
| 3 | Wed 2026-05-27 | Full data + rotation aug + depth channel + multi-positive loss | [phase3_full_data_and_aug.ipynb](notebooks/phase3_full_data_and_aug.ipynb) | [day3_phase3_report.md](reports/day3_phase3_report.md) |
| 4 | Thu 2026-05-28 | Hyperparameter tuning + error analysis | [phase4_tuning_error_analysis.ipynb](notebooks/phase4_tuning_error_analysis.ipynb) | [day4_phase4_report.md](reports/day4_phase4_report.md) |
| 5 | Fri 2026-05-29 | Per-pixel paradigm switch + frontier-LLM head-to-head | [phase5_per_pixel_and_llm.ipynb](notebooks/phase5_per_pixel_and_llm.ipynb) | [day5_phase5_report.md](reports/day5_phase5_report.md) |
| 6 | Sat 2026-05-30 | Production pipeline + Streamlit UI + model card | — | [day6_phase6_report.md](reports/day6_phase6_report.md) |
| 7 | Sun 2026-05-31 | Tests (45 passing) + README + final report | — | [day7_phase7_report.md](reports/day7_phase7_report.md) |

## Dataset

Cornell Grasping Dataset (Jiang, Moseson & Saxena, 2011). 885 RGB-D images of
240 distinct household objects, ~8 000 annotated oriented grasp rectangles
(positive + negative). The official server is dead as of 2026 —
`data/README.md` documents the Wayback mirror used.

I test on folder 03 (100 photos) and train on the other nine (785 photos). Papers call
this an object-wise split, because the test objects are kept out of training. One object
breaks that rule (see [Known problems](#known-problems)).

`data/raw/` is gitignored. [data/README.md](data/README.md) has the download links.
Unpack the archives so the folders `01` to `10` sit in `data/raw/cornell/extracted/`.

## Primary metric (locked)

Jiang et al. 2011 **rectangle metric**: a prediction is correct iff there
exists a ground-truth positive grasp with **IoU > 0.25** AND **angular
difference < 30°**. Most papers that score on Cornell report it.

## Architecture

```mermaid
flowchart LR
    IMG["RGB image (any size)"] --> PRE["resize 224 + ImageNet norm"]
    PRE --> BB["ResNet-18 backbone (ImageNet-pretrained)"]
    BB --> HEAD["dropout 0.3 + linear head: 6-vec cx,cy,w,h,sin2θ,cos2θ"]
    HEAD --> DEC["decode_prediction: oriented rect in 640x480 frame"]
    DEC --> OUT["GraspPrediction: corners, angle, confidence, latency"]

    subgraph train["train (src/train.py)"]
        D["Cornell 785 imgs, object-wise split"] --> AUG["rot 30 + multi-positive closest-GT loss"] --> PRE
    end
    subgraph serve["serve (src/predict.py, app.py)"]
        OUT --> UI["Streamlit overlay + metrics + LLM head-to-head"]
    end
    CFG["config/config.yaml (single source of truth)"] -.-> train
    CFG -.-> serve
```

## Project layout

```
Robotic-Grasp-Prediction/
├── README.md                       this file
├── app.py                          Streamlit demo (upload → grasp + LLM head-to-head)
├── config/config.yaml              single source of truth (paths, recipe, thresholds, refs)
├── requirements.txt · .gitignore
├── data/
│   ├── README.md                   dataset provenance + Wayback download instructions
│   ├── raw/                        (gitignored) extracted Cornell folders 01..10
│   └── processed/                  (gitignored) cached splits
├── src/
│   ├── cornell.py                  loader, GraspRect, IoU + Jiang metric, make_rect
│   ├── baselines.py                random / centre-heuristic / depth-antipodal
│   ├── dataset*.py · torch_models.py · models_phase{4,5}.py   research models per phase
│   ├── trainer*.py                 research training loops
│   ├── data_pipeline.py            ⭐ shared config + loader + preprocess_image
│   ├── predict.py                  GraspPredictor + GraspPrediction + CLI
│   ├── evaluate.py                 reproduce 0.770 + latency benchmark
│   ├── train.py                    config-driven champion retrain (--smoke)
│   ├── viz.py                      shared grasp-rectangle renderer
│   └── llm_grasp_eval.py           frontier-LLM head-to-head harness
├── notebooks/                      phase1..phase5 executed research notebooks
├── models/
│   ├── P4_tuned_champion.pt        shipped checkpoint (gitignored, not published yet)
│   └── model_card.md               HF/Google-format card
├── results/
│   ├── EXPERIMENT_LOG.md · metrics.json · llm_vs_custom.csv
│   ├── phase{1..6}_*.png/.csv      plots + leaderboards per phase
│   └── ui_screenshot.png
├── reports/                        day1..day7 + final_report.md
└── tests/                          45 tests (cornell, dataset/models, phase3, production, phase7)
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q    # 45 tests. 2 are skipped without the photos and my checkpoint.

# Get Cornell folders 01-10. The links are in data/README.md (the official server is down).
# Unpack them into data/raw/cornell/extracted/.

# My trained checkpoint is not published, so you cannot check the 0.770 yourself yet.
# This trains your own. The settings are the same, but on plain RGB and not with depth in
# the blue channel. I have no saved full run of it, so I do not know its score.
python src/train.py --evaluate    # 40 epochs -> models/champion_reproduced.pt

# Score it. This writes over results/phase6_evaluation.json, which the app shows.
python src/evaluate.py --checkpoint models/champion_reproduced.pt

# Predict one photo (add --json for JSON).
python src/predict.py --image <rgb.png> --checkpoint models/champion_reproduced.pt

# The app loads models/P4_tuned_champion.pt, so copy your model there first.
cp models/champion_reproduced.pt models/P4_tuned_champion.pt
streamlit run app.py
```

## Iteration Summary

### Phase 1: Domain Research + Dataset + 3 Baselines — 2026-05-25

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** Three non-learning baselines on Cornell (object-wise split, 100 test images, 542 positives) under the Jiang IoU>0.25 / angle<30° metric. Random = 1.0 %, image-centre + median size = 4.0 %, depth-edge antipodal = 17.0 %.<br><br>
**What worked best:** B3, the depth-edge heuristic. It takes the pixels nearer than the table, fits a box with `cv2.minAreaRect` and grips across the narrow side. I first wrote that its box follows the object. It does not. Its depth limit has a unit error, so almost the whole table counts as the object. In all six [example photos](results/phase1_depth_baseline_qualitative.png) its box is in the same place. The 17 % is also from before I fixed an angle bug (see the Phase 2 report).

</td>
<td align="center" width="24%">

<img src="results/phase1_failure_decomposition.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** Too little overlap is the bigger problem (81 to 99 of 100 photos). But the angle is also wrong in about half (47 to 64). So the CNN in Phase 2 has to get both right.<br><br>
**Surprise:** Chance is 1.0 %, not the 5 to 15 % I expected. Random boxes almost never overlap a labelled grasp enough. 1 of 100 did.<br><br>
**Research:** Jiang 2011 — original Cornell + IoU/angle metric, adopted verbatim. Lenz 2014 was the first deep model, at 75.6 % object-wise. So Phase 2's CNN must clear B3 by ≥ 50 pp.<br><br>
**Best Model So Far:** B3 depth + antipodal — **17.0 %** accuracy on the object-wise held-out split.

</td>
</tr>
</table>

### Phase 2: Five CNN/ViT Architectures Head-to-Head — 2026-05-26

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** Five deliberately different models on the same Phase-1 object-wise split (200 train / 100 test) and the same Jiang metric. M1 TinyRedmonCNN from-scratch (35.0 %), M2 ResNet-18 regressor ImageNet-pretrained (**55.0 %**), M3 ResNet-18 hybrid head with 18-way angle classifier (13.0 %), M4 GGCNNTiny per-pixel quality map (0.0 %), M5 TinyViT from-scratch (47.0 %).<br><br>
**What worked best:** M2 ResNet-18 regressor — ImageNet transfer + a unified 6-vec (cx, cy, w, h, sin(2θ), cos(2θ)) output. +38 pp over the Phase-1 B3 baseline; median angle err 6.1°, median IoU 0.293.

</td>
<td align="center" width="24%">

<img src="results/phase2_accuracy_bar.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** I tried an 18-way angle classification head (M3). It loses by **42 pp** to sin/cos regression (M2) on the same backbone. The (cx, cy, w, h) regression branch collapses to noise (median IoU 0.004). My guess is that the angle loss drowned out the box loss, with only 11 examples per angle bin. This is one run with one loss weight, so it does not rule out angle classes. The design that won is the one Redmon and Angelova used in 2015: predict the sine and cosine of twice the angle.<br><br>
**Surprise:** The ViT and the CNN miss in different ways. M5 TinyViT has the **highest** median IoU (0.364) but a high angle error (36.8°). 32 of its 53 misses have enough overlap and the wrong angle, against 8 of 45 for M2. My guess is that its 16-pixel patches lose the fine detail that shows the angle.<br><br>
**Research:** Redmon & Angelova ICRA 2015: their network predicts a grasp as six numbers. M2 uses the same six on a newer backbone. The angle classes in M3 are my own test, not theirs. Dosovitskiy ICLR 2021 — predicted ViTs would underperform on 200 images; M5 instead failed *differently* from CNNs, suggesting hybrid ViT-localise + CNN-orient for Phase 3.<br><br>
**Best Model So Far:** M2 ResNet-18 regressor — **55.0 %** Jiang accuracy on the object-wise split.

</td>
</tr>
</table>

### Phase 3: Full Data + Rotation Aug + Depth Channel + Multi-Positive Loss — 2026-05-27

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** Four separate changes on top of Phase-2 M2: (a) 4× larger training set (200 → 785 imgs, Cornell archives 04 to 10), (b) rotation aug ±30° with grasp transform, (c) depth in place of the blue channel (Redmon 2015), (d) multi-positive closest-GT loss. Five experiments: E3.1 control 0.730, E3.2 rot 0.700, E3.3 depth 0.710, E3.4 multi-pos 0.730, **E3.5 all-knobs union 0.770 (+22 pp vs Phase-2 M2)**.<br><br>
**What worked best:** E3.5, all three changes together (rotation, depth in blue, multi-positive loss). It scored 0.770, four photos more than the E3.1 control. That is one run each on 100 photos, so it could be chance. E3.5 is about level with Lenz 2014 obj-wise (0.756).

</td>
<td align="center" width="24%">

<img src="results/phase3_leaderboard.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** 18 of the 22 points came with the bigger training set: 0.550 on 200 photos, 0.730 on 785. The learning rate, epochs and batch size changed too, so I cannot say all 18 came from the data.<br><br>
**Surprise:** No single change beat the control (0.730). Rotation alone scored 0.700, depth in blue 0.710 and the multi-positive loss 0.730. These gaps are two or three photos, so I read nothing into them. But the multi-positive loss did help the angle. The median angle error fell from 10.5° to 5.4°.<br><br>
**Research:** Redmon 2015 put depth in the blue channel. E3.3 tried this. That test was not fair (see Phase 4). Redmon 2015 also shifts and turns each photo at random. E3.2 tried the turning, with labels that were a little squeezed (see [Known problems](#known-problems)). Morrison 2018 GG-CNN — multi-positive supervision (adopted via cheaper closest-GT loss in E3.4, accuracy-neutral but best single-knob median IoU).<br><br>
**Best Model So Far:** E3.5 all-knobs ResNet-18 — **77.0 %** Jiang accuracy on the object-wise split (median IoU 0.404, median angle err 4.9°).

</td>
</tr>
</table>

### Phase 4: Hyperparameter Tuning + Error Analysis — 2026-05-28

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** An 11-trial Optuna sweep (`lr`, `weight_decay`, `rotation_deg`, `batch_size`) on the E3.5 stack, tuned on a held-out validation folder (07). I fixed the final run at 40 epochs before I scored it on test folder 03. A 25-epoch run with the same settings scored 0.750 there. I also ran a 4-channel RGB+depth test and an image-wise split. Tuned champion = **0.780** Jiang accuracy, a new project best (+1 pp over E3.5's 0.770).<br><br>
**What worked best:** P4 tuned config (`wd=2.6e-4, lr=1.2e-3, rot=30, bs=16`) retrained on the full 785 images at 40 epochs — new object-wise champion at 0.780 (median IoU 0.445, median angle err 5.6°).

</td>
<td align="center" width="24%">

<img src="results/phase4_leaderboard.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** Tuning is near-saturated — a clean held-out sweep buys only +1 pp and the gap to Redmon 2015 (0.849) still sits at 6.9 pp. Of the 22 misses, 16 had too little overlap and 12 had the wrong angle (6 had both). Both matter. My guess was that closing the gap needs a per-pixel detector. Phase 5 tried one, but that test was not fair. Redmon's 0.849 comes from a global regressor too.<br><br>
**Surprise:** Depth as a 4th channel (RGB kept intact) scored 0.700, against 0.730 without depth and 0.710 with depth in blue. I first read that as proof that depth does not help. It is not. My code flips the photo, and in some runs also turns it. It leaves the depth map as it was. So in about half the training photos the depth map was mirrored and did not match the photo. I have not run it again yet.<br><br>
**Research:** Redmon & Angelova 2015 — same-paradigm 0.849 is the honest target the 8-pp gap chases. They also put depth in the blue channel, and they report much better results that way than with plain RGB. Akiba 2019 (Optuna TPE) — the cheap held-out sweep pattern.<br><br>
**Best Model So Far:** P4 tuned ResNet-18 regressor — **78.0 %** Jiang accuracy on the object-wise split (median IoU 0.445, median angle err 5.6°).

</td>
</tr>
</table>

### Phase 5: Per-Pixel Paradigm Switch + Frontier-LLM Head-to-Head — 2026-05-29

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** A per-pixel model against the single-rectangle ("global") one. The per-pixel `ResNet18-FCN` starts from the same ImageNet backbone as the global model. It scored **0.420**, and the global control scored **0.690**. Two per-pixel networks trained from scratch (GG-CNN-v2 and GR-ConvNet-lite) scored 0.000. I also sent 40 test photos to three language models.<br><br>
**What worked best:** The global model. It scored 0.690 as a plain RGB control and 0.780 with the full Phase 4 setup.

</td>
<td align="center" width="24%">

<img src="results/phase5_leaderboard.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** The per-pixel test was not fair, so it does not show which kind of model is better. My code draws every per-pixel grasp 62.5 px tall, and the labels are about 24 px. The global model picks its own height, so only the per-pixel side is hurt. The epochs, learning rate and weight decay were different too. I have not scored it again yet.<br><br>
**Surprise:** The per-pixel model had 39 misses with the right angle and too little overlap, against 8 for the global one. The wrong box height explains part of that. ImageNet weights did help: without them it drops from 0.420 to 0.190.<br><br>
**Research:** Morrison 2018 (GG-CNN) trains on all the labelled grasps, so GG-CNN-v2 painted all of them too. That did not help: 0.000, against 0.040 with one blob. Kumra 2020 (GR-ConvNet) reports 0.966 object-wise on Cornell with a per-pixel network.<br><br>
**Best Model So Far:** P4 tuned ResNet-18 **global** regressor, **78.0 %** Jiang accuracy in the Phase 4 notebook.

</td>
</tr>
</table>

### Phase 6: Production Pipeline + Streamlit UI + Model Card — 2026-05-30

**What was built:** a config-driven `train` / `evaluate` / `predict` / `app` stack
around the champion. `evaluate`, `predict` and the app share one `preprocess_image`.
**Check:** the saved `P4_tuned_champion.pt` scores **0.770** in the new `evaluate.py`
and in the original research harness. A CPU run gives the same. Steady-state latency is
**7.1 ms/img on MPS (141 img/s)** and 328 ms on CPU. The model card follows the
HF/Google format with an explicit limitations + hardware-safety section.

**What is still wrong:** the model was trained with depth in the blue channel. Both
checks give it plain RGB, so they had to agree. With depth it scored 0.780 in the
Phase 4 notebook (median IoU 0.445). With plain RGB it scores 0.770 (median IoU 0.396).
I first put the gap down to one test image. The weights, the photos and the scoring are
the same. The input is not. I have not retrained it on plain RGB yet. 0.770 is what
ships, so that is the number I report.

### Phase 7: Testing + README + Consolidation — 2026-05-31

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** No new modelling — the closing session pins trust instead. Added a data-free unit layer (config contract, object-wise split no-leakage, shared renderer, prediction DTO) on top of the Phase-6 production smoke path, taking the suite to **45 passing** in 13 s.<br><br>
**What worked best:** Splitting the tests in two. Some need the Cornell photos and the 45 MB checkpoint, and they are skipped without them. The rest always run. On a clean checkout 43 tests pass and 2 are skipped. With the photos and the checkpoint in place, one test checks that the saved model scores 0.770, plus or minus 0.02.

</td>
<td align="center" width="24%">

<img src="results/phase5_leaderboard.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** The score has a local test, but there is no CI yet. Another test checks that `preprocess_image` gives the same tensor for a PIL image and an array. No test compares the app's input with the input the model was trained on. That is why the depth problem got through.<br><br>
**Surprise:** The highest-value work in the final session wasn't tuning — it was documentation rot. The README still described a Phase-1-only repo and pointed at a `scripts/fetch_cornell.sh` that was never written; that rot makes a strong result look untrustworthy.<br><br>
**Research:** Google *Rules of ML* #29: train on the same input you serve. The shipped model breaks this rule. Mitchell et al. 2019 (Model Cards) — model card re-checked against the shipped 0.770.<br><br>
**Best Model So Far:** P4 tuned global ResNet-18 regressor, **0.770** Jiang accuracy (unchanged). It is about level with Lenz 2014 (0.756) and 7.9 pp under Redmon 2015 (0.849).

</td>
</tr>
</table>

## Production demo

The Streamlit app (`streamlit run app.py`) takes an example or uploaded image,
overlays the predicted grasp (mint box, pink jaw plates), and shows the live
metrics plus the carried-forward frontier-LLM head-to-head. The picture at the top of
this page is an example prediction, drawn the way the app draws it.

## Consolidated leaderboard (object-wise, n=100 unless noted)

| Rank | Model | Phase | Acc | Median IoU | Median ∠err |
|-----:|-------|:-----:|----:|-----------:|------------:|
| 1 | **P4 tuned ResNet-18 global regressor** ⭐ | 4 | **0.770** | 0.396 | 5.5° |
| 2 | E3.5 all-knobs (rot+depth-blue+multipos) | 3 | 0.770 | 0.404 | 4.9° |
| 3 | E3.1 full-data control | 3 | 0.730 | 0.405 | 10.5° |
| 3 | E3.4 multi-positive loss | 3 | 0.730 | 0.428 | 5.4° |
| 5 | E3.3 depth-as-blue | 3 | 0.710 | 0.420 | 9.9° |
| 6 | P4 4-ch depth (clean) · E3.2 rot aug | 3/4 | 0.700 | — | — |
| 8 | E5.0 RGB global control | 5 | 0.690 | 0.417 | 8.0° |
| 10 | M2 ResNet-18 (200 photos) | 2 | 0.550 | 0.293 | 6.1° |
| 11 | M5 TinyViT (scratch) | 2 | 0.470 | 0.364 | 36.8° |
| 12 | E5.3 ResNet18-FCN per-pixel (pretrained) | 5 | 0.420 | 0.251 | 8.5° |
| 14 | B3 depth-edge antipodal (heuristic floor) | 1 | 0.170 | 0.159 | 37.0° |
| 17 | B1 random · M4, E5.1 and E5.2 per-pixel (scratch) | 1/2/5 | 0.000 to 0.010 | 0.000 | 22° to 46° |

Row 1 is the shipped model on plain RGB, as the app runs it. With depth it scored 0.780.
The per-pixel rows (E5.3, M4, E5.1 and E5.2) were scored with boxes that are too tall, so
they are not a fair comparison. All 17 ranks are in the [final report](reports/final_report.md).
One of my 21 models is in neither table: the 25-epoch run of the Phase 4 settings. It scored 0.750, so it would be third.

**Published Cornell scores (object-wise):** Lenz 2014 = 0.756. Redmon and Angelova 2015 =
0.849 with the same kind of model as mine. Their best model, MultiGrasp, gets 0.871.
Zhang & Sun 2023 = 0.978.

My score comes from one held-out folder of 100 photos. Lenz, Redmon and Angelova report
five-fold averages. So the 1.4 point gap to Lenz means nothing.

## Frontier-LLM head-to-head

I sent 40 test photos, picked at random, to three language models. They got no training
examples.

| Model | Acc | Median IoU | Latency/img | Est. cost/1k |
|-------|----:|-----------:|------------:|--------:|
| Phase 5 control CNN (0.690 on all 100 photos) | 0.75 | 0.395 | 0.017 s | ~$0 |
| codex / GPT-5.5 | 0.75 | 0.419 | 41.0 s | $50 |
| claude / opus | 0.25 | 0.000 | 16.6 s | $22.50 |
| claude / haiku | 0.15 | 0.000 | 18.1 s | $1.50 |

The CNN in this table is not the shipped model. The shipped model gets 28 of the same 40
right (0.70), in about 7 ms a photo on a Mac GPU. GPT-5.5 gets 30 right. Its 41 s include
the start of its command-line tool. The costs are my estimates, not measured.

Claude Opus scored 0.25, but part of that is my test. On 15 of the 40 photos it seems to
answer as if the photo were half the size. My prompt also asks for counterclockwise
angles, and my scorer reads them as clockwise. That can change GPT-5.5's score too.
Neither fault explains Claude Haiku's 0.15. Only one of its answers looks half size, and
34 of its 40 angles are 0° or 90°, which come out the same both ways. The answers are
saved in `results/phase5_llm_cache/`. I have not scored them again yet.

## Known problems

In December 2026 I checked this repo against its own saved results and the main papers it
cites. I corrected the text. None of my scores changed. The faults in the code are still
there, each with a note next to it. Fixing them means scoring or training again, and I
have not done that yet.

**In the shipped model**

- The app and the scoring script give it plain RGB. It was trained with depth in the blue
  channel. It scores 0.770 with plain RGB and 0.780 with depth.
- In training, the depth map was not flipped or turned with the photo, so it often did not
  match. Every run with depth in Phases 3 and 4 has this fault.
- With rotation on, my code measures the labels in the squeezed 224×224 photo and never
  stretches them back. So even a perfect answer comes out with the wrong shape, and up to
  8° off. `src/train.py` has this fault too.

**In my tests**

- **Per-pixel models (Phases 2 and 5).** My code draws every per-pixel grasp 62.5 px tall,
  and the labels are about 24 px. Even perfect maps only reach a median IoU of 0.39 to
  0.46. The Phase 5 models also had different epochs, learning rate and weight decay from the global
  one.
- **Language models (Phase 5).** The prompt and the scorer turn angles in opposite
  directions. And if I double the 15 answers where Opus seems to use half the size, 13 of
  them land within 25 px of GPT-5.5's.
- **Depth baseline (Phase 1).** The depth is in millimetres and the limit was meant as
  metres. So almost the whole table counts as the object. The 0.170 is also from before I
  fixed an angle bug.
- **All object-wise scores.** Each one is a single run on the same 100 photos, so a gap of
  a few photos could be chance. In Phases 2 and 3 I also picked the best model by its score on these
  photos, so 0.770 may be a little high. One object is on both sides of the split: a large
  spoon, in 1 of the 100 test photos.

**In the repo**

- My trained checkpoint is not published, so nobody else can check the 0.770 yet.
- This repo had the two Lenz 2014 numbers swapped until December 2026. The right ones are
  0.756 object-wise and 0.739 image-wise ([Lenz et al.](https://arxiv.org/abs/1301.3592),
  Table III).

**In the notebooks**

The notebooks are the original runs, so I left them alone. These are the main errors in them:

- All five still show the old Lenz numbers.
- The Phase 1 and 2 notebooks give Redmon's speed as 13 ms. It is 76 ms.
- The Phase 2 and 4 notebooks call my scores directly comparable to the published ones.
  The comparison is only rough.
- The Phase 2, 4 and 5 notebooks use 73 % for GG-CNN. That is its image-wise score. Its
  object-wise score is 69 %.
- The Phase 2 notebook says the 18-way angle classifier is Redmon's design and that
  their network was trained from scratch. Neither is true.
  [Redmon and Angelova 2015](https://arxiv.org/abs/1412.3128) predict the sine and
  cosine of twice the angle, like my M2. They pretrained on ImageNet.
- The Phase 3 notebook credits Lenz with putting depth in the blue channel. That is
  also from Redmon and Angelova.
- The Phase 3 notebook says only the amount of data changed after Phase 2. The learning
  rate, epochs and batch size changed too.
- The Phase 5 notebook says three runs agree that depth hurts. Those runs were not fair
  (see Key finding 7).
- The Phase 5 notebook calls its per-pixel test clean and its scores directly comparable.
  That test was not fair either (see Key finding 5).
- The Phase 1, 3 and 4 notebooks call the 2023 paper "Cao". It is by
  [Zhang and Sun](https://pmc.ncbi.nlm.nih.gov/articles/PMC10057080/).

Running the notebooks again writes the old numbers and the old name back into
`results/`. Run them in order, because Phase 3 looks up the old name in
`results/metrics.json`.

## Models Compared

21 custom models + 3 frontier LLMs: 3 Phase-1 baselines (random, centre+median-size, depth-edge antipodal) + 5 Phase-2 learned models (M1 TinyRedmonCNN, M2 ResNet-18 regressor, M3 ResNet-18 hybrid head, M4 GGCNNTiny, M5 TinyViT) + 5 Phase-3 ablations on the M2 stack (E3.1 full-data control, E3.2 +rotation aug, E3.3 +depth-as-blue, E3.4 +multi-positive loss, E3.5 all-knobs union) + 4 Phase-4 runs (P4 tuned 40-ep champion, P4 tuned 25-ep ablation, P4 4-channel depth clean, P4 4-channel all-knobs) + 4 Phase-5 paradigm tests (E5.0 RGB global control, E5.1 GG-CNN-v2, E5.2 GR-ConvNet-lite, E5.3 ResNet18-FCN) and a 3-way frontier-LLM head-to-head (Claude Opus, Claude Haiku, Codex GPT-5.5), plus an 11-trial Optuna sweep, an image-wise retrain, and the per-pixel ablation grid. The champion is still the **P4 tuned global regressor**, 77.0 % as shipped. The Phase 5 per-pixel runs need a fair rescore before they say anything about that kind of model.
