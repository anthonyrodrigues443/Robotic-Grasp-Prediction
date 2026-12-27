# Final Report — Robotic Grasp Prediction (DL-3)
**Project window:** 2026-05-25 → 2026-05-31 (Phases 1–7)
**Champion:** `P4_tuned_champion.pt` — ImageNet-pretrained ResNet-18 global regressor
**Headline number:** **0.770 Jiang accuracy** (object-wise Cornell folder-03, n=100). The saved model gives this score on CPU and on MPS. The checkpoint is not published yet, so nobody else can check it.

---

## 1. Problem & metric

Predict a single 2-D oriented grasp rectangle `(cx, cy, w, h, θ)` for a parallel-jaw
gripper from an RGB image of one tabletop object. Dataset: **Cornell Grasping
Dataset** (Jiang, Moseson & Saxena 2011) — 885 RGB-D images, ~240 objects, ~8 000
annotated grasps.

**Primary metric (locked Phase 1):** the **Jiang rectangle metric** — a prediction
is correct iff some ground-truth positive grasp has **IoU > 0.25 AND angular
difference < 30°**. Chosen because most papers that score on Cornell report it.
Split is **object-wise**, the more honest generalisation
setting. Folder 03 is held out, and none of its photos are used in training. We split
by folder number. By Cornell's object list ([public copy](https://github.com/adewan-ai/ObjectGrasping/blob/master/processedData/z.txt)),
one object sits on both sides: a large spoon, in 1 of the 100 test photos.

## 2. The seven-phase arc

| Phase | Day | Question | Champion that day | Acc |
|------:|:---:|----------|-------------------|----:|
| 1 | Mon 05-25 | What's the non-learning floor? | B3 depth-edge antipodal heuristic | 0.170 |
| 2 | Tue 05-26 | Which of 5 architectures wins? | M2 ResNet-18 global regressor | 0.550 |
| 3 | Wed 05-27 | Data, aug, depth, or loss? | E3.5 all-knobs union | 0.770 |
| 4 | Thu 05-28 | Can tuning close the gap to Redmon? | P4 Optuna-tuned (40 ep) | 0.780* |
| 5 | Fri 05-29 | Does a per-pixel paradigm beat global? | not settled, the test was not fair (finding 5) | 0.420 (per-pixel) |
| 6 | Sat 05-30 | Does the *saved artifact* reproduce? | productionised, verified | 0.770 |
| 7 | Sun 05-31 | Tests + docs + consolidation | — | 0.770 (shipped) |

\* The Phase 4 notebook gave the model depth in the blue channel, the way it was trained,
and got 0.780. The app gives it plain RGB, and it gets **0.770**. Both Phase 6 harnesses
give that number, and so does a CPU run. The weights are the same. 0.770 is what ships, so
that is the number I report.

## 3. Consolidated leaderboard (object-wise, n=100 unless noted)

| Rank | Model | Phase | Acc | Median IoU | Median ∠err |
|-----:|-------|:-----:|----:|-----------:|------------:|
| 1 | **P4 tuned ResNet-18 global regressor** ⭐ | 4 | **0.770** | 0.396 | 5.5° |
| 2 | E3.5 all-knobs (rot+depth-blue+multipos) | 3 | 0.770 | 0.404 | 4.9° |
| 3 | E3.1 full-data control | 3 | 0.730 | 0.405 | 10.5° |
| 3 | E3.4 multi-positive loss | 3 | 0.730 | 0.428 | 5.4° |
| 5 | E3.3 depth-as-blue | 3 | 0.710 | 0.420 | 9.9° |
| 6 | P4 4-ch depth (clean) | 4 | 0.700 | 0.402 | 7.5° |
| 6 | E3.2 rotation aug | 3 | 0.700 | 0.369 | 8.0° |
| 8 | E5.0 RGB global control | 5 | 0.690 | 0.417 | 8.0° |
| 9 | P4 4-ch depth (all-knobs) | 4 | 0.610 | 0.324 | 5.7° |
| 10 | M2 ResNet-18 (200 photos) | 2 | 0.550 | 0.293 | 6.1° |
| 11 | M5 TinyViT (scratch) | 2 | 0.470 | 0.364 | 36.8° |
| 12 | E5.3 ResNet18-FCN per-pixel (pretrained) | 5 | 0.420 | 0.251 | 8.5° |
| 13 | M1 TinyRedmonCNN (scratch) | 2 | 0.350 | 0.156 | 11.9° |
| 14 | B3 depth-edge antipodal (heuristic) | 1 | 0.170 | 0.159 | 37.0° |
| 15 | M3 ResNet-18 hybrid (18-way angle head) | 2 | 0.130 | 0.004 | 8.6° |
| 16 | B2 centre + median-size | 1 | 0.040 | 0.083 | 24.0° |
| 17 | B1 random | 1 | 0.010 | 0.000 | 46.0° |
| 17 | M4 GGCNNTiny, E5.1 and E5.2 per-pixel (scratch) | 2/5 | 0.000 | 0.000 | 22° to 44° |

The per-pixel rows (E5.3, M4, E5.1 and E5.2) were scored with boxes that are too tall, so
they are not a fair comparison (finding 5). One of my 21 models is not in this table: the
25-epoch run of the Phase 4 settings. It scored 0.750, so it would be third.

**Versus published Cornell baselines (object-wise):** Lenz 2014 = 0.756. Redmon & Angelova
2015 = 0.849 with the same kind of model as mine. Their best model, MultiGrasp, gets
0.871. Zhang & Sun 2023 = 0.978.
Our score is about level with Lenz. It comes from one held-out folder of 100 photos,
and theirs is a five-fold average. So the 1.4 point gap means nothing.

## 4. Frontier-LLM head-to-head (Phase 5, n=40, picked at random)

| Model | Acc | Median IoU | Latency/img | Est. cost/1k |
|-------|----:|-----------:|------------:|--------:|
| Phase 5 control CNN (0.690 on all 100 photos) | 0.75 | 0.395 | 0.017 s | ~$0 |
| codex / GPT-5.5 | 0.75 | 0.419 | 41.0 s | $50 |
| claude / opus | 0.25 | 0.000 | 16.6 s | $22.50 |
| claude / haiku | 0.15 | 0.000 | 18.1 s | $1.50 |

The CNN in this table is the Phase 5 control, not the shipped model. The shipped model
gets 28 of the same 40 right (0.70), in about 7 ms a photo on a Mac GPU. GPT-5.5 gets 30
right with no training. It takes 41 s a photo. The costs are my estimates, not measured.

Claude Opus scored 0.25, but part of that is my test. On 15 of the 40 photos it seems to
answer as if the photo were half the size. My prompt also asks for counterclockwise
angles, and my scorer reads them as clockwise. That can change GPT-5.5's score too.
Neither fault explains Claude Haiku's 0.15. Only one of its answers looks half size, and
34 of its 40 angles are 0° or 90°, which come out the same both ways. I have not scored
the answers again yet.

## 5. Findings

1. **Most of the gain from 0.550 to 0.770 came with more training photos.** The same
   ResNet-18 scored 0.550 with 200 photos and 0.730 with 785. The learning rate, epochs and
   batch size changed too, so I cannot say all 18 points came from the photos.
2. **Training on the nearest labelled grip about halved the angle error.** At first I
   trained on one fixed label per photo (E3.1). Then I trained each prediction on the label
   nearest to it, and changed nothing else (E3.4). The median angle error fell from 10.5° to
   5.4°, and the accuracy stayed at 0.730. My other runs agree. I trained the
   single-rectangle model ten times on these 785 photos. The five runs with this loss have a
   median angle error of 4.9° to 5.7°. The five without it have 7.5° to 10.5°. Runs on
   other photos are less clear. My Phase 2 model (200 photos, one fixed label) had 6.1°, and
   the 12 runs with this loss on other splits had 5.2° to 7.4°.
3. **The three Phase 3 changes together scored best, but it could be chance.** Rotation,
   depth in blue and the multi-positive loss each scored the same as the control (0.730)
   or lower. Together (E3.5) they scored 0.770, four photos more. That is one run each on
   100 photos.
4. **ImageNet weights helped in the one test that isolates them.** Without them my per-pixel
   model drops from 0.420 to 0.190.
5. **My per-pixel models scored lower than my global one, but the test was not fair.** The
   best one got 0.420 against 0.690. My code draws every per-pixel grasp 62.5 px tall, and
   the labels are about 24 px. The epochs, learning rate and weight decay were different
   too. Published per-pixel networks do much better on this dataset (GR-ConvNet 0.966,
   Zhang & Sun 0.978, both object-wise). I have not scored mine again yet.
6. **GPT-5.5 can find a grasp, but it is slow and costs far more.** On the 40 photos it
   gets 30 right and the shipped CNN gets 28. The CNN wins on speed (7 ms against 41 s)
   and on cost (almost nothing against my estimate of about $50 per 1,000 calls).
7. **I do not know yet if depth helps.** Depth in the blue channel scored 0.710 and depth
   as a 4th channel 0.700, against 0.730 without depth. Those tests were not fair. My code
   flips the photo, and in some runs also turns it. It leaves the depth map as it was. So
   in about half the training photos the depth map was mirrored and did not match the
   photo. Redmon & Angelova report much better results with depth than with plain RGB. I
   have not run it again yet.

## 6. Production system (Phase 6–7)

- **One preprocessing function** (`src/data_pipeline.preprocess_image`) shared by
  evaluate, predict and the UI. It gives the model plain RGB. The shipped model was
  trained with depth in the blue channel. So the app's input does not match the input the
  model was trained on. I have not retrained it on plain RGB yet.
- `src/predict.py` — `GraspPredictor`, ~7 ms/img on MPS, JSON CLI.
- `src/evaluate.py` — one-command re-verification of 0.770 + latency benchmark.
- `src/train.py`: trains with the Phase 4 settings on plain RGB (`--smoke` for a quick
  check).
- `app.py` — Streamlit demo: upload → grasp overlay + metrics + LLM head-to-head.
- `models/model_card.md` — HF/Google-format card with explicit limitations + safety.
- **Tests:** 45. They cover the research modules (cornell/dataset/models), the production
  path, and units that need no data (config, split, renderer, prediction DTO). Two of them
  need the photos and the checkpoint. One of those checks that the saved model scores
  0.770, plus or minus 0.02. There is no CI yet.

## 7. Limitations & future work

- **One grasp, one object.** No clutter, collision, or reachability reasoning.
- **Plain RGB in the app.** Transparent and low-texture objects are a likely weak spot. I
  do not know yet if depth would help (finding 7).
- **Not hardware-validated** — any physical deployment needs force feedback + e-stop.
- **The 7.9-pp gap to Redmon 2015.** My 0.770 is not a ceiling for global regressors.
  Redmon's 0.849 comes from one. I know of three faults on my side. The app gives the model
  plain RGB, and it was trained with depth in the blue channel. With depth it scores
  0.780. That depth map also did not match the photo in training, because my code flips
  and turns the photo and leaves the depth as it was. And with rotation on, my code
  measures the labels in the squeezed 224×224 photo and never stretches them back. So even
  a perfect answer comes out up to 8° off. `src/train.py` has this last fault too, so it
  has to be fixed before the next training run. I have not fixed these and retrained yet.
  There are also two differences I have not tested. They crop the middle 320×320
  pixels before resizing, so the object looks bigger to the network. And they make 3,000
  training examples from each photo, while my champion saw each photo 40 times.
- **The per-pixel and language model scores need a fair rescore** (findings 5 and 6). The
  language model answers are in this repo. The Phase 5 checkpoints are not.
- **One test folder.** In Phases 2 and 3 I also picked the best model by its score on
  folder 03. So 0.770 may be a little high.

## 8. Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                        # 45 tests. 2 are skipped without the photos and my checkpoint
# Get Cornell folders 01-10 (links in data/README.md) and unpack them into
# data/raw/cornell/extracted/. My checkpoint is not published, so train your own. This uses
# the same settings, but plain RGB. I have no saved full run of it, so I do not know its score.
python src/train.py --evaluate                                      # -> models/champion_reproduced.pt
python src/evaluate.py --checkpoint models/champion_reproduced.pt   # score + benchmark
python src/predict.py --image <rgb.png> --checkpoint models/champion_reproduced.pt
cp models/champion_reproduced.pt models/P4_tuned_champion.pt        # the app loads this name
streamlit run app.py             # interactive demo
```
