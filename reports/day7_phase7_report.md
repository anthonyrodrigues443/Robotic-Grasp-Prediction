# Phase 7: Testing + README + Consolidation — Robotic Grasp Prediction
**Date:** 2026-05-31
**Session:** 7 of 7

## Objective
Close the project: full pytest coverage of the production path *and* its pure
logic, a README that reads like a mini paper (architecture diagram, consolidated
leaderboard, frontier head-to-head, UI screenshot), and a single consolidated
final report. No new modelling — Phase 6 already proved the artifact reproduces
0.770; today is about making the work verifiable and legible to a cold reader.

## Research & References
1. **pytest "skipif" pattern for artifact-dependent tests** — the Phase-6
   production tests skip without the (gitignored) checkpoint/data; Phase 7 adds a
   *data-free* layer so coverage survives a clean checkout. Guided splitting tests
   into "needs artifacts" vs "pure logic."
2. **Google's Rules of ML, #29 (train/serve skew).** `test_phase7_coverage` checks that
   `preprocess_image` gives the same tensor for a PIL image and an array. **Later
   correction:** it does not compare that tensor with the Phase 4 training input, which
   had depth in the blue channel. So it did not catch the problem in the Phase 6 report,
   6.1.
3. **Mitchell et al. 2019 (Model Cards)** — the existing card was reviewed for
   consistency with the shipped 0.770 numbers during consolidation.

How this shaped the session: rather than chase the 7.9-pp gap to Redmon, I spent the
final session on *trust*: reproducibility, coverage, and documentation. **Later
correction:** I also wrote that this makes the per-pixel result and the LLM head-to-head
credible. Both tests had faults in them (see the Phase 5 report).

## What was done

### 7.1 — Data-free unit coverage (`tests/test_phase7_coverage.py`, 9 tests)
**Method:** exercise the production helpers with no checkpoint/data —
`load_config` contract, `resolve_path` (abs + relative), `object_wise_split`
no-leakage with lightweight stubs, `preprocess_image` PIL≡ndarray equivalence,
`viz.render_grasp` returns a Figure (with/without GT), and the `GraspPrediction`
DTO (`to_dict` serialisable, `to_grasp_rect` round-trips the centre).
**Result:** 9/9 pass in 3.3 s on a clean path.
**Interpretation:** the suite now has real coverage of config, split, renderer,
and the prediction contract even where the artifacts are absent — the Phase-6
smoke tests skip there.

### 7.2 — Full suite
**Result:** **45 passing** (36 prior + 9 new), 13 s. No errors, no new skips on
this machine (data + checkpoint present, so the production smoke path runs and checks the
accuracy against 0.770, plus or minus 0.02). On a clean checkout 43 pass and 2 are skipped.

### 7.3 — Documentation consolidation
- `reports/final_report.md` — 8-section consolidated write-up: problem/metric, the
  7-phase arc, the 17-row consolidated leaderboard, the frontier table, the five
  findings, the production system, limitations, and a reproduce block.
- `README.md` — fixed stale Phase-5 status → Phase-7 complete; corrected the
  project layout (was still showing only Phase-1 files) and the Setup section
  (removed a reference to a `scripts/fetch_cornell.sh` that was never written →
  point at `data/README.md`); added a Mermaid architecture diagram, the
  consolidated leaderboard, the frontier-LLM table, a production-demo section
  embedding `results/ui_screenshot.png`, and Phase 6/7 iteration blocks.

## Consolidated leaderboard (object-wise, n=100)
| Rank | Model | Phase | Acc |
|-----:|-------|:-----:|----:|
| 1 | **P4 tuned ResNet-18 global regressor** ⭐ | 4 | **0.770** |
| 2 | E3.5 all-knobs union | 3 | 0.770 |
| 12 | ResNet18-FCN per-pixel (pretrained) | 5 | 0.420 |
| 17 | per-pixel from scratch (M4/E5.1–5.2) | 2/5 | 0.000 |

(Full 17-row table + the n=40 frontier head-to-head in `reports/final_report.md`.)

## Key Findings
1. **The shipped score has a local test.** It checks that the saved model scores 0.770 on
   folder-03, plus or minus 0.02. It needs the photos and the checkpoint. There is no CI
   yet.
2. **Coverage survives a clean checkout.** Splitting tests into artifact-dependent
   (skip) vs pure-logic (always run) means `pytest` stays green for a reviewer who
   clones without downloading over 4 GB of Cornell data.
3. **Documentation debt was real.** The README still described a Phase-1-only repo
   and pointed at a script that never existed — exactly the kind of rot that makes
   a strong result look untrustworthy. Consolidation was the highest-value use of
   the final session, not more tuning.

## Error Analysis
No model changes, so the failure profile is the same as in Phase 6. My 0.770 is not a
ceiling for global regressors. Redmon's 0.849 comes from one.

## Next Steps
- Project complete. Optional future work: retrain on plain RGB, so the app's input matches
  the training input. Flip and turn the depth map with the photo, and test depth again.
  Then find out what causes the 7.9-pp gap to Redmon. Their model is a global regressor
  too, so the approach itself is not the limit. A *pretrained* per-pixel decoder
  (segmentation-pretrained backbone) is also still untested. Out of scope for this 7-day
  build.

## References Used Today
- [1] pytest docs, *Skip and xfail* — https://docs.pytest.org/en/stable/how-to/skipping.html
- [2] Google, *Rules of ML* (Rule #29) — https://developers.google.com/machine-learning/guides/rules-of-ml
- [3] Mitchell et al. (2019), *Model Cards for Model Reporting* — https://arxiv.org/abs/1810.03993

## Code Changes
- **New:** `tests/test_phase7_coverage.py` (9 tests), `reports/final_report.md`,
  `reports/day7_phase7_report.md`.
- **Modified:** `README.md` (status, layout, setup, architecture diagram,
  consolidated leaderboard, frontier table, UI screenshot, Phase 6/7 blocks).
- **Verification:** `pytest -q` → 45 passing.
