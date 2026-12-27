# Phase 5: Per-Pixel Paradigm Switch + Frontier-LLM Head-to-Head — Robotic Grasp Prediction
**Date:** 2026-05-29
**Session:** 5 of 7

**Later correction (December 2026):** two tests in this report were not fair. My code draws the per-pixel grasps too tall (see 5.3), and my prompt and my scorer turn angles in opposite directions (see the model comparison). The scores below are the original ones. I have not scored anything again yet.

## Objective
Phase 4 ended with a hypothesis, not a result: *"Global-regression heads saturate ~0.78 on Cornell object-wise. Closing to Redmon's 0.849 likely needs a different paradigm — a per-pixel grasp-quality detector (GG-CNN / GR-ConvNet) that proposes localised grasps rather than regressing one global box."* Phase 5 builds that detector properly and tests the claim head-on.

Three pre-registered questions, all on the **Jiang rectangle metric** (correct iff some GT positive has IoU > 0.25 **and** angle error < 30°), object-wise, test = folder 03:

1. **Does a per-pixel model beat the 0.78 global regressor?** I compared a `ResNet18-FCN` with the global regressor. Both start from the same ImageNet-pretrained backbone. One predicts per-pixel maps and the other predicts one 6-vec.
2. **Was Phase 2's GG-CNN 0.0 just data starvation?** Re-run the *identical* `GGCNNTiny` on 4× the data (785 imgs) with proper **multi-grasp** targets painted from *all* positives.
3. **Frontier-LLM head-to-head:** can Claude Opus/Haiku and Codex GPT-5.5 localise a grasp from the raw image, and how do accuracy / latency / cost compare to the CNN?

## Research & References
1. **Morrison, Corke & Leitner (2018), *Closing the Loop for Robotic Grasping* (RSS)** — GG-CNN: per-pixel quality + cos2θ/sin2θ + width maps, supervised from *every* labelled grasp. This is the multi-grasp target representation Phase 2 lacked (it painted a single blob). — https://arxiv.org/abs/1804.05172
2. **Kumra, Joshi & Sahin (2020), *Antipodal Robotic Grasping using GR-ConvNet* (IROS)** — residual generative grasp CNN, SOTA-adjacent on Cornell. `GRConvNetLite` is a shrunk version (conv-down → 5 residual blocks → transposed-conv up + skip). — https://arxiv.org/abs/1909.04810
3. **Redmon & Angelova (2015), *Real-Time Grasp Detection Using CNNs* (ICRA)**: the same-paradigm global-regression target (object-wise 0.849) this project has chased since Phase 3.
4. **Internal carry-over (Phase 2/4):** in Phase 2 the pretrained M2 (0.550) beat M1 from scratch (0.350). Three runs with depth scored under the control (0.730). So all Phase-5 models are **RGB-only**. (Later correction: those runs were not fair, because the depth map was not flipped or turned with the photo.) Also, the paradigm test puts a per-pixel head on the *pretrained* backbone.

How research shaped the experiments: Morrison's multi-grasp target is *why* we rebuild GG-CNN with all-positives maps; Kumra's residual net is the "better architecture" control; the internal prior is *why* both sides of the headline experiment start from the same pretrained backbone.

## Dataset
| Metric | Value |
|--------|-------|
| Source | Cornell Grasping Dataset (folders 01–10, 885 images) |
| TEST (held out) | folder 03, n=100 (identical to Phases 2–4) |
| TRAIN | folders 01,02,04–10 — n=785 |
| Positives/image | median 5, mean 5.8, max 25 |
| Per-pixel target | (quality, cos2θ, sin2θ, width) maps painted from **all** positives, 112² |
| Primary metric | Jiang IoU>0.25 ∧ angle<30° (object-wise) — same as Phases 1–4 |

**Engineering note:** target maps are painted once per dataset and cached; horizontal-flip augmentation is applied on the cached tensors (spatial flip + sin2θ sign negation, which is exact up to a 1-px registration offset on the smooth Gaussian blobs). This turned each epoch from painting-bound (~22 s) to compute-bound (~6 s), a ~3.7× speedup that made the 7-training session feasible in one notebook run.

## Experiments

### Experiment 5.0: Global-regression control (anchor)
**Method:** ResNet-18 (ImageNet-pretrained), global 6-vec head — the Phase-2/3/4 paradigm — trained on the *same* RGB + hflip data the per-pixel models see, Phase-4 tuned hyperparameters (lr=1.2e-3, wd=2.6e-4), 35 epochs.
**Result:** **0.690** acc, median IoU 0.417, median angle 8.0°. (The project record is the full Phase-4 stack at 0.780; 0.690 is the RGB-only anchor for the per-pixel models.)

### Experiment 5.1: GG-CNN-v2 — rescue the Phase-2 0.0
**Hypothesis:** Phase 2's 0.0 was data starvation + single-blob targets; full data + multi-grasp maps should rescue it.
**Method:** identical `GGCNNTiny` (119K params), 785 imgs, multi-grasp targets, 35 epochs.
**Result:** **0.000** (median angle 40.6°, about random). 4× the data and multi-grasp targets did not move it off zero.

### Experiment 5.2: GR-ConvNet-lite (from scratch, residual + skip)
**Hypothesis:** a *better* per-pixel architecture closes the gap.
**Method:** `GRConvNetLite` (1.8M params, 5 residual blocks + skip), from scratch, 35 epochs.
**Result:** **0.000** acc (median angle 21.9° — it learned *some* orientation, but never localises). A bigger network from scratch did not move off zero either.

### Experiment 5.3: ResNet18-FCN, the same backbone with a per-pixel head
**Hypothesis (the Phase-4 prediction):** a per-pixel head on the pretrained backbone beats the global regressor and approaches Redmon.
**Method:** ResNet-18 pretrained encoder + FPN-style decoder → 112² per-pixel maps. Same backbone and pretraining as E5.0. 30 epochs, lr 1e-3, weight decay 1e-4. (E5.0 had 35 epochs, lr 1.2e-3 and weight decay 2.61e-4.)
**Result:** **0.420** acc, median IoU 0.251. The global regressor got 0.690.
**Later correction:** this test was not fair, so it does not show which kind of model is better. `decode_grasp_map` sets every grasp to 25 px tall in the 224 frame. That is 62.5 px in the photo, and the labels are about 24 px. The global model picks its own height, so only the per-pixel side is hurt. The training settings were different too. Published per-pixel networks do much better on Cornell (GR-ConvNet 0.966, Zhang & Sun 0.978, both object-wise). I have not scored mine again yet.

## Head-to-Head Comparison (object-wise, folder 03)
| Rank | Model | Paradigm | Pretrained | Accuracy | Median IoU | Params |
|---:|---|---|---|---:|---:|---:|
| — | *Redmon 2015 (ref)* | global-reg | yes | *0.849* | — | — |
| — | *P4 tuned champion (ref)* | global-reg | yes | *0.780* | *0.445* | 11.2M |
| 1 | **GlobalReg_ResNet18 (control)** | global-reg | yes | **0.690** | 0.417 | 11.2M |
| 2 | ResNet18-FCN | per-pixel | yes | 0.420 | 0.251 | 11.3M |
| 3 | GRConvNet-lite | per-pixel | no | 0.000 | 0.000 | 1.8M |
| 3 | GGCNN-v2 | per-pixel | no | 0.000 | 0.000 | 119K |

## Key Findings
1. **My per-pixel models scored lower than my global one (0.420 against 0.690), but the test was not fair.** See 5.3.
2. **The Phase-2 GG-CNN 0.0 was not (only) data starvation.** Full data + multi-grasp targets still scored 0.000. Both from-scratch per-pixel nets (GG-CNN-v2, GR-ConvNet-lite) are stuck at zero. I do not know why yet. The GG-CNN paper mentions no pretraining, so missing pretraining does not explain it.
3. **ImageNet weights helped in the one test that isolates them.** Without them the ResNet18-FCN drops from 0.420 to 0.190.
4. **The per-pixel model misses on overlap far more often.** It has **39** misses with the right angle and too little overlap, against **8** for the global head. The wrong box height explains part of that.
5. **Multi-grasp targets and the skip connection did not help.** Without them the scores were 0.040 and 0.060, and with them 0.000. These are four and six photos.

## Frontier Model Comparison (n=40 folder-03 sample, identical Jiang scorer)
| Model | Accuracy | Median IoU | Latency/img | Est. cost/1k | Verdict |
|---|---:|---:|---:|---:|---|
| Custom: Global ResNet18 | 0.75 | 0.395 | 0.017 s | $0.00 | fastest + free |
| codex / gpt-5.5 | 0.75 | 0.419 | 41.0 s | $50.00 | ties on acc, best IoU |
| Custom: ResNet18-FCN | 0.50 | 0.271 | 0.029 s | $0.00 | boxes drawn too tall |
| claude / opus | 0.25 | 0.000 | 16.6 s | $22.50 | low, part of it is my test |
| claude / haiku | 0.15 | 0.000 | 18.1 s | $1.50 | low, and my test does not explain it |

**GPT-5.5 genuinely ties the custom CNN on grasp accuracy (0.75) and edges it on median IoU (0.419 vs 0.395)** — a frontier model is competitive at grasp localisation from raw pixels. But it is ~2,400× slower (41 s vs 17 ms on a Mac GPU) and costs far more (I estimate about $50 per 1,000 calls, against almost nothing). The CNN here is the Phase 5 control. The Phase 4 model that ships gets 28 of the same 40 right (0.70). Latency includes CLI startup; the cost math reflects equivalent direct-API usage. The custom n=40 numbers (0.75 / 0.50) run above the full-folder-03 figures (0.69 / 0.42) due to subset sampling variance.

**Later correction:** Opus scored 0.25, but part of that is my test. The two faults below do not explain Haiku's 0.15. Only one of its answers looks half size, and 34 of its 40 angles are 0° or 90°, which come out the same both ways.
- **Half the size.** On 15 of the 40 photos Opus gave a centre with both numbers under 200. GPT-5.5's centres are all near the middle, around (318, 272). If I double those 15 answers, 13 land within 25 px of GPT-5.5's. So Opus seems to have answered as if the photo were half the size.
- **Angle direction.** The prompt asks for counterclockwise angles. `make_rect` turns a positive angle clockwise on the screen. For a grip tilted by 15° to 75° that can turn a hit into a miss, or a miss into a hit. It covers 7 of GPT-5.5's 40 angles and 16 of Opus's.
- I first wrote that the Claude models get the angle right and the place wrong. I never scored the angle on its own, and Haiku answered exactly 0° on 32 of the 40 photos.

The answers are saved in `results/phase5_llm_cache/`. I have not scored them again yet.

## Error Analysis
- The per-pixel model has 39 misses with the right angle and too little overlap, against 8 for the global head. The wrong box height (see 5.3) explains part of that.
- From-scratch per-pixel nets converge on orientation (GR-ConvNet median angle 21.9°) long before localisation — they paint roughly-right grasp *angles* across the image but never concentrate quality on the object, so argmax lands off-target → IoU 0.
- Output-resolution sanity: perfect maps score 0.90 / 0.99 / 1.00 at 56² / 112² / 218², so the 112² map resolution is not the limit. But their median IoU is only 0.393 / 0.441 / 0.459, because the decoder draws every grasp too tall. So the decoder does cost overlap.

## Next Steps
- **Phase 6 (Sat):** production pipeline + interactive UI around the **global regressor** (the best score here): `src/train.py`, `src/predict.py`, `src/evaluate.py`, model card, and a Streamlit app that takes an image and overlays the predicted grasp + (optionally) the runner-up frontier-LLM grasp for contrast. Drop the per-pixel models from production and keep them documented.
- **Later correction:** a fair test needs the right box height, the same training settings on both sides, and a rescore. After that, a *pretrained* per-pixel decoder (e.g., a segmentation-pretrained backbone+decoder) would be the next thing to try.

## References Used Today
- [1] Morrison, Corke, Leitner (2018). *Closing the Loop for Robotic Grasping: A Real-time, Generative Grasp Synthesis Approach.* RSS. https://arxiv.org/abs/1804.05172
- [2] Kumra, Joshi, Sahin (2020). *Antipodal Robotic Grasping using Generative Residual Convolutional Neural Network.* IROS. https://arxiv.org/abs/1909.04810
- [3] Redmon, Angelova (2015). *Real-Time Grasp Detection Using Convolutional Neural Networks.* ICRA.
- [4] Internal: Robotic-Grasp Phase 2/4 reports (ImageNet pretraining, depth runs).

## Code Changes
- `src/dataset_phase5.py` (new) — `GraspMapDataset` (precomputed, cached multi-grasp target maps + on-the-fly hflip), `paint_target_maps` (all-positives quality/cos2θ/sin2θ/width painter, with `multi_grasp` + `sigma_frac` ablation flags), `decode_grasp_map` (smoothed-argmax → GraspRect, scored by the same Jiang metric as the global head).
- `src/models_phase5.py` (new) — `GRConvNetLite` (residual + optional skip, from scratch, 112² out) and `ResNet18FCN` (pretrained encoder + FPN decoder, 112² out, `pretrained` ablation flag).
- `src/llm_grasp_eval.py` (new) — frontier-LLM grasp harness: Claude (image-path-in-prompt) + Codex (`-i` image) CLI calls, defensive parsing, append-only idempotent cache, 2026 cost model. Mirrors the Fraud-Detection `mark_phase5` pattern.
- `notebooks/phase5_per_pixel_and_llm.ipynb` (new, 38 cells, 0 errors, 0 fake display-only cells) — all training/eval/ablation/LLM-scoring inline.
- `results/metrics.json` — appended `phase_5` (phases 1–4 preserved).
- `results/EXPERIMENT_LOG.md` — Phase-5 section.
- `results/phase5_{target_maps, leaderboard, training_curves, ablation, failure_decomposition, champion_qualitative, llm_comparison}.png`, `results/phase5_{leaderboard, ablation, failure_decomposition}.csv`, `results/llm_vs_custom.csv`, `results/phase5_headline_summary.json`, `results/phase5_llm_cache/`.
- `models/P5_*.pt` (gitignored) — global control, GG-CNN-v2, GR-ConvNet-lite, ResNet18-FCN, and the best-per-pixel champion.
