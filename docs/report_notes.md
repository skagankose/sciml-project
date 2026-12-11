# Findings log for the final report

Every result, cost, run time and incident, recorded as it happens so that the final report (due 2026-12-11)
can be written from it (owner, 2026-11-10). Numbers come from the job outputs named next to them.

* Tables and figures are regenerated from the pulled outputs with
  `HPC3_USER=skose bash cluster/pull.sh && .venv/bin/python scripts/findings.py`, which writes
  `outputs/findings/` (`runs.csv`, `attempts.csv`, training curves, time breakdown, released rollouts).
* The tables below are copies of those outputs on the date given; rerun the script for current values.
* Decisions and their reasons stay in `docs/decisions.md` (D-numbers); this file records what was observed.

## 1. Pipeline check: The Well's released checkpoints (milestone 1, gate D2)

### Summary for the report

We validated our data and evaluation pipeline by running The Well's own trained models through it, with no
training. The released CNextU-Net and TFNO checkpoints reproduce the paper's test results:
* **One-step test VRMSE** (Table 2): CNextU-Net 0.6688 against the published 0.6699 (−0.2%), TFNO 0.6634
  against 0.6566 (+1.0%).
* **Rollouts from frame 0** (Table 3): above 10 in both windows (steps 6–12 and 13–30), as published:
  CNextU-Net 36 / 35, TFNO 142 / 169.
* **Not reproduced: the validation values** (Table 5). The paper scored validation on a random draw of 20
  batches per epoch, which cannot be recomputed. On every validation window the released checkpoints score
  0.70 (CNextU-Net, published 0.48) and 0.68 (TFNO, published 0.86).

Scope: this validates data loading, normalisation, windowing, the model forward passes and the metric. It
does not validate our training; that is the separate replication (24 h runs, postponed by the owner).

### How the check was done

1. **Checkpoints.** The released `rayleigh_benard` checkpoints of CNextU-Net
   (`polymathic-ai/UNetConvNext-rayleigh_benard`, revision c5fa0f7) and TFNO (`polymathic-ai/TFNO-rayleigh_benard`,
   revision 7d35135) from Hugging Face, pinned by revision and sha256. Loaded into our model classes and
   checked bitwise-equal to upstream's.
2. **Data.** The same dataset as the paper: server files dated 2024-12-05, the official splits, and the
   v1.0.1 normalisation statistics (`stats.yaml` identical to ours). Read through our pipeline
   (`PersistentWellDataset`), whose samples are bitwise-identical to upstream `WellDataset`'s.
3. **Upstream comparison** (`scripts/compare_upstream.py`, real data, 2026-11-08): our rollouts match
   upstream's exactly (max abs difference 0.0 for every model), and our VRMSE equals upstream's exactly and
   NumPy's to 1e-7.
4. **Scoring.** Every window of the valid and test splits (175 trajectories, 34,300 one-step windows each),
   with the same code our trained models are scored with. Two protocols: ours (physical units) and the
   paper's (normalised units). Plus the paper's rollout: 30 steps from frame 0 of every trajectory.
5. **Runs.** Job 59154129 (2026-11-07) found the TFNO mismatch, job 59224204 (2026-11-08) passed, and job
   59407152 (2026-11-09, paid `gpu` partition, A100, commit f42b2e2) is the final run with the rollouts.

What we had to find out on the way (D20):
* The paper's test values are in normalised units. Physical units give lower scores (0.224, 0.300), only
  because VRMSE's eps damps velocity in the first ~50 frames, where the fluid is nearly still. From frame 50
  on, both units agree to four digits.
* The released TFNO needs its paper-era forward pass. The Well's code then skipped TFNO's Fourier blocks (an
  upstream bug, fixed in e430160 on 2025-11-17), so the released TFNO is in effect a per-pixel MLP. With the
  current forward it scores ~10. Upstream issue #49 notes outdated paper numbers and Hub checkpoints.
* The owner's pass criterion (2026-11-08) was "ours ≤ published" in our units; it passed for both models
  and splits.

### One-step VRMSE (Table 2 of the paper)

| Model | Split | Ours (physical units) | Paper's protocol (normalised units) | Published | Difference |
|---|---|---|---|---|---|
| CNextU-Net | test | 0.2238 | **0.6688** | 0.6699 | −0.2% |
| TFNO | test | 0.3003 | **0.6634** | 0.6566 | +1.0% |
| CNextU-Net | valid | 0.2344 | 0.7006 | 0.4807 | +45.7% |
| TFNO | valid | 0.3047 | 0.6754 | 0.8568 | −21.2% |

* **The published test values are reproduced to within 1%.**
* The published valid values are not reproduced. The paper's validation scored one random draw of 20 batches
  per epoch, so it cannot be repeated exactly (D20).
* The units matter on the first ~50 frames only, where the fluid is nearly still. In physical units VRMSE's
  eps damps velocity there, so our scores are lower. From frame 50 on, both units agree to four digits.
* The released TFNO only works with its paper-era forward pass, which skipped the FNO blocks (upstream bug,
  fixed in e430160 on 2025-11-17). It is in effect a per-pixel MLP. With today's forward it scores ~10 (D20).

### Rollouts from frame 0 (Table 3 of the paper)

30 autoregressive steps from the first 4 frames of every trajectory, in normalised units as the paper-era
trainer did. The values are window means over steps and trajectories. The paper reports ">10" for every RB
model in both windows.

| Split | Window | CNextU-Net, normalised | CNextU-Net, physical | TFNO, normalised | TFNO, physical |
|---|---|---|---|---|---|
| test | steps 6–12 | **36.1** | 9.28 | **142** | 37.1 |
| test | steps 13–30 | **34.7** | 16.5 | **169** | 73.9 |
| valid | steps 6–12 | 39.0 | 9.98 | 155 | 40.0 |
| valid | steps 13–30 | 39.0 | 18.5 | 196 | 84.8 |

* **The paper's ">10" is reproduced on test, in both windows, for both models.**
* Velocity produces all of it. On test, buoyancy and pressure stay at 0.01–0.6 over all 30 steps; velocity_x
  and velocity_y reach tens to hundreds. From frame 0 the velocity field has almost no spatial variance, so
  any velocity error is large relative to it.
* It depends strongly on the Rayleigh number. Test, steps 13–30, normalised units, per Rayleigh number
  (35 trajectories each):

  | Ra | CNextU-Net mean | CNextU-Net median | share > 10 | TFNO mean | TFNO median | share > 10 |
  |---|---|---|---|---|---|---|
  | 1e6 | 80.4 | 69.3 | 100% | 371 | 307 | 100% |
  | 1e7 | 45.4 | 41.8 | 100% | 238 | 249 | 100% |
  | 1e8 | 27.5 | 30.5 | 71% | 132 | 165 | 97% |
  | 1e9 | 13.8 | 15.2 | 51% | 74.7 | 70.6 | 74% |
  | 1e10 | 6.7 | 1.7 | 34% | 32.5 | 7.1 | 49% |
  | all | 34.7 | 23.9 | 71% | 169 | 126 | 84% |

  At low Ra convection starts later, so frames 4–34 are still nearly still and VRMSE stays ill-conditioned.
  At Ra = 1e10 most CNextU-Net rollouts are below 10 by steps 13–30.
* So ">10" says more about where the rollouts start than about the models. The models still differ
  (CNextU-Net about 4× lower than TFNO), but mostly in how much spurious velocity they add to a nearly
  still fluid at low Ra. Our study's rollouts start at frames 20, 80 and 140 instead (D15).
* Figures: `outputs/findings/released_paper_rollout_test.{pdf,png}` (and `_valid`): field mean in both
  units with the middle 50% of trajectories, and the four fields separately.

### Cost and run time of the pipeline check

* About 80 min per split (valid and test) on an A100, both models, one-step plus rollouts. Job 59397615
  (free-gpu, 2 h limit) timed out in the test split. `released_a100.sbatch` now allows 4 h.
* Job 59407152 ran on the paid partition with 4 cores (36 SU per hour): 2 h 21 min, **84 SU billed**
  (`sacct`), after 5.4 h in the queue. The earlier free-gpu passes (59154129, 59224204, 59397615) used
  3.2 GPU-hours at no cost.

## 2. Budgets fixed from pilot timings (milestone 2)

### Summary for the report

Done before the 10% runs, and the 10% runs confirmed the predictions.
* **Budgets:** 1 h and 4 h of training on one A100 (from the abstract), counted as GPU training time only
  (owner, 2026-11-08; D24). The data-loading benchmark showed that shared storage (`/pub`) delivers ~98
  samples/s into one node, while AViT can use 170–330 per second of GPU time. A wall-clock budget would have
  given AViT about half its steps, so the comparison would partly measure our storage. Waiting is logged
  and reported separately.
* **Batch 64 and fp32 for all models** (The Well's batch size): the profile showed it fits in A100 80 GB
  memory for every model. TFNO cannot use bf16 (no bf16 FFT in torch; D8).
* **Learning rate 1e-3 for all models**, from an equal-budget search on validation data.
* **Job settings:** 8 cores (7 data-loading workers) per job; job time limit 10 h, then 14 h on the paid
  partition, because real time exceeds the GPU budget.

### Pilots

* **Profile** (2026-11-08, batch 8–64, fp32 and bf16): batch 64 fits every model in fp32 (peak allocated
  memory CNextU-Net 58.7 GB, TFNO 44.9, AViT 7.4, ConvLSTM 23.6).
* **Data-loading benchmark** (`rbbench bench-data`, CPU node, 2026-11-08): our persistent loader is 1.2–1.4×
  faster than upstream's. `/pub` delivers about 0.5 GB/s, 97.7 samples/s with 8 workers, into one node; 15
  workers were slower.
* **The first replication attempt** (2026-11-08) was I/O-bound: 5.75–47 s per step instead of 0.55–1.42,
  because upstream `WellDataset` reopens the HDF5 file for every sample. Fixed with `PersistentWellDataset`
  (D23).
* **Learning-rate search** (below): its 9 runs gave the step times used to plan the budgets.

### Pilot predictions against the 10% runs

| batch 64, fp32, A100 | CNextU-Net | TFNO | AViT |
|---|---|---|---|
| GPU seconds per step: pilot / 10% runs | 1.19 / 1.19 | 0.55 / 0.55 | 0.19 / 0.19 |
| Steps in 4 h: pilot / 10% runs | 12,080 / 12,122–12,194 | 26,170 / 26,339–26,352 | 74,320 / in progress |
| Epochs in 4 h on 10% data: pilot / 10% runs | 28 / 28 | 61 / 61 | 173 / ~172 (projected) |
| Real hours for 4 h: pilot estimate / 10% runs | ~6.0 / 5.2–6.0 | ~8.0 / 6.9–7.1 | ~9.7 / ~13.5 (projected) |

* GPU step times and steps per budget matched the pilots to within 1%. Every run stopped within 1 s of its
  4 h budget (14,400.0–14,400.7 s).
* Real time matched for CNextU-Net and TFNO. AViT took longer than predicted, because the storage stalls
  were longer and more frequent than during the pilots.
* The budgets were unaffected, since they count GPU time; the cost was (SU are charged on wall time).

### Storage stalls (`/pub`)

* Between stalls the data loader keeps up with every model: the median wait per logged interval is 0.
* Nearly all waiting comes from stalls of 5–22 min. AViT seed 0: 13 stalls over 5 min, 3.3 of its 3.6 h
  of waiting. TFNO seed 0: 13 stalls, 2.0 of 2.5 h.
* The stalls hit every running job at the same moments, on different nodes (hpc3-gpu-l54-03, -05 and -06).
  So they are a property of the shared filesystem, not of one node. Examples (Pacific time, 2026-11-09):
  17:34–17:41 (four runs), 22:42–23:04 (four runs), then every 20–40 min until AViT's crash at 02:44.
* Stalls grew longer (15–22 min instead of 5–8) after both AViT runs started at 21:14. Our logs cannot tell
  whether our own reads contributed.
* A copy of the 10% subset on each node's local disk (140 trajectories × 200 frames × 512 × 128 × 4 fields in
  float32, ~29 GB) would remove this dependency. It is not implemented yet.
* Local disk on the GPU nodes (`sinfo -N -p gpu -o "%N %G %d %m"`, owner, 2026-11-21): the four A100 nodes
  (hpc3-gpu-l54-03 to -06, 2 A100s each) have 1.83 TB of local disk and 256 GB of memory; the A30 nodes 1.83 TB,
  the V100 nodes 228 GB. The full training split (~294 GB) fits twice per A100 node, so the 100% runs copy it to
  the job's `$TMPDIR` first (`STAGE_DATA=1`, `rbbench stage-data`; docs/final_plan.md WP1).
* First 100% runs (array 59905410, paid, commit e69e7e9, 2026-11-21):
  * The copy (35 files, 293.6 GB, checked against the download record) took 3.4–9.3 min, at 0.53–1.43 GB/s, on
    hpc3-gpu-l54-03 and -05.
  * CNextU-Net 100% seed 0 (task 2) completed: 12,142 steps in 4 h of GPU training, waiting for data for 9 s in
    all (the 10% runs waited 0.8–1.1 h). The training process took 4.37 h of wall time, plus the 4.4 min copy.
    Short-validation VRMSE: 0.51 at 1 h, 0.168 at 4 h (10%: 1.04 / 0.167 for seed 0).
  * Incident: the other five tasks (3, 6, 7, 10, 11) started after the Dedalus setup job had written
    `env/hpc3-dedalus-conda.yml` into the project folder (16:43). That untracked file made the tree dirty, so
    `train-task` refused to start; the wrapper retried twice and gave up. About 15 min each (copy plus three
    starts), ~50 SU in all, no training lost. Fix: the snapshot is committed. Lesson: no setup job that writes
    into the repository while training tasks can still start.
* Resubmission (array 59907862, rows 3, 6, 7, 10, 11, commit 9e56e06): row 3 (CNextU-Net 100% s1) started on
  hpc3-gpu-l54-03 at 18:10 PST. Its copy took 7.8 min (0.63 GB/s). At 19:20 it had trained 3,000 steps in 3,566 s of GPU
  time (1.19 s per step, as at 10%) and waited for data 4.3 s; wall 3,745 s. Rows 6, 7, 10 and 11 had not started
  (no log) at 19:20.
* Outcome (2026-11-22): rows 3, 6, 7 and 11 completed; row 10 failed at launch in a `/pub` outage. See section 10.

### Learning-rate search (2026-11-08 to 11-09)

Equal-budget search, one rate per model (D7). 20 min of GPU training each, 10% data, seed 0, batch 64, fp32,
on free-gpu. Arrays 59374848, 59390860 and 59393014. Details are in `outputs/lr_search/lr_search.md`.

| Validation VRMSE after 20 min | 1e-4 | 5e-4 | 1e-3 |
|---|---|---|---|
| CNextU-Net | 0.841 | 0.469 | **0.408** |
| TFNO | 0.603 | 0.358 | **0.302** |
| AViT | 0.646 | 0.332 | **0.257** |

* Every model chose 1e-3, the top of the grid. The owner kept the three-rate grid (no 2e-3).
* GPU busy share was 24–75% of wall time; the rest was waiting for data from `/pub` and overhead.
* Incidents: tasks 2 and 3 died from a `/pub` error (`Errno 70 Communication error on send`), and tasks 6 and
  7 were preempted. All were resumed and finished.

## 3. Core study: 10% runs (rows 0, 1, 4, 5, 8, 9 of `tasks/train.jsonl`)

10% of the training trajectories (140 trajectories, 4 per regime, 27,440 training windows), batch 64, fp32,
learning rate 1e-3, warmup 500 steps then cosine over the 4 h budget. The budget counts GPU training time
only (D24); checkpoints at 1 h and 4 h. Parameters: CNextU-Net 18.58M, TFNO 19.28M, AViT 18.57M.

### Status and time (2026-11-11: all six complete; `outputs/findings/runs.csv`)

| Run | Status | Attempts | Training h | Data wait h | Other h | Wall h | GPU busy | Steps | Epochs | Val 1 h | Val 4 h | SU est. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CNextU-Net s0 | complete | 2 (free-gpu, gpu) | 4.00 | 1.13 | 0.91 | 6.05 | 66% | 12,122 | 28 | 1.043 | **0.167** | 189 |
| CNextU-Net s1 | complete | 2 (free-gpu, gpu) | 4.00 | 0.81 | 0.37 | 5.18 | 77% | 12,194 | 28 | 0.772 | **0.178** | 191 |
| TFNO s0 | complete | 1 (gpu) | 4.00 | 2.54 | 0.32 | 6.86 | 58% | 26,339 | 61 | 0.508 | **0.310** | 274 |
| TFNO s1 | complete | 1 (gpu) | 4.00 | 2.82 | 0.32 | 7.14 | 56% | 26,352 | 61 | 0.524 | **0.325** | 286 |
| AViT s0 | complete | 2 (gpu, gpu) | 4.00 | 6.07 | 0.99 | 11.07 | 36% | 74,978 | 175 | 0.468 | **0.161** | 443 |
| AViT s1 | complete | 2 (gpu, gpu) | 4.00 | 7.32 | 0.89 | 12.20 | 33% | 75,060 | 175 | 0.418 | **0.167** | 488 |

"Val" is the short validation during training (64 fixed validation windows, physical units), not the test
evaluation. "Other" is startup, validation, checkpoint writes and steps replayed after a resume.

* AViT's first attempts (array 59407148) crashed on `/pub` `Errno 70` after 1.65 / 1.68 h of training. The
  second attempts (array 59428460, both on hpc3-gpu-l54-05) resumed from `last_resume.pt` at steps 28,249 /
  29,105, replaying ~2,500 steps, and ran 5.5 / 6.6 h of wall time. Seed 1 started 4 h after seed 0, when a
  second A100 came free.
* The AViT runs span two commits (f42b2e2, then 4c0d3a8). Nothing on the training path changed between them
  (only evaluation, aggregation and provenance code), and the config hash is the same (`f3560de7`).
* After 4 h of GPU time AViT leads on short validation (0.161 / 0.167), just ahead of CNextU-Net (0.167 /
  0.178); TFNO is at 0.310 / 0.325.

**Time per run, by component** (hours; 10% runs measured, range over seeds; `reports/midproject.tex` Table 8):

| Hours per run | CNextU-Net | TFNO | AViT |
|---|---|---|---|
| Queue wait before training | 0.1–0.9 | 0.5–0.7 | 6.7–8.8 |
| GPU training (budget) | 4.0 | 4.0 | 4.0 |
| Waiting for data | 0.8–1.1 | 2.5–2.8 | 6.1–7.3 |
| Start-up (+ replays after preemption/crash) | 0.13–0.65 | 0.14–0.15 | 0.68–0.69 |
| Validation | 0.01–0.02 | 0.02–0.10 | 0.18 |
| Checkpoint writes | 0.23–0.24 | 0.08–0.15 | 0.03–0.13 |
| Allocated time of training | 5.2–6.0 | 6.9–7.1 | 11.1–12.2 |
| Test evaluation job (1 h + 4 h) | 0.87–0.95 | 0.57 | 0.34–0.38 |
| Queue wait before evaluation | 1.0–14.0 | 1.9–2.4 | 3.0–3.3 |
| 100% projected: data wait / allocated / evaluation | 1.0–2.0 / 5.5–6.5 / ~0.9 | 3.0–4.5 / 7.5–9 / ~0.6 | 9.5–12.5 / 14–17 / ~0.4 |

A run that starts once spends ~0.15 h in start-up; SU = 40 × allocated hours.

### Throughput and memory (A100 80 GB, batch 64, fp32)

| Model | Steps per training second | Samples per training second | Peak GPU memory reserved |
|---|---|---|---|
| CNextU-Net | 0.84 | 54 | 64.8 GB |
| TFNO | 1.83 | 117 | 56.9 GB |
| AViT | 5.2 | 333 | 8.8 GB |

* In 4 h of GPU time at 10% data, CNextU-Net sees 28 epochs, TFNO 61 and AViT 175.
* `/pub` delivers at most ~98 samples/s into one node (D23 benchmark). TFNO needs 117/s and AViT 333/s, so
  both wait for data even without stalls. AViT spent 55–60% of its wall time waiting (6.1 / 7.3 h of
  11.1 / 12.2 h); its GPU was busy 33–36% of the time.
* Why AViT needs a seventh of the memory (2026-11-13): parameters are not the cause (~19M each; weights, gradients
  and AdamW's two moments ≈ 0.3 GB). Activations stored for the backward pass dominate, and they scale with the grid
  a layer works on. AViT's patch embedding turns 512 × 128 into 32 × 8 tokens (patch 16), so its 8 blocks see
  256 × 432 numbers per sample. CNextU-Net's outer stages (42 channels, expanded 4× in each ConvNeXt block, plus
  skips) and all 4 of TFNO's Fourier layers (128 channels, plus FFT buffers; lifting to 256) work on all 65,536
  points. A rough count of stored activations, ~30M numbers per sample for AViT against ~200M (TFNO) and ~250M
  (CNextU-Net), gives ~8 / ~50 / ~65 GB at batch 64 in fp32, close to the measured 8.8 / 48.6 / 60.9 GB
  allocated. The same patching explains AViT's speed per step and its patch-sized artifacts in the snapshots.

### Pointwise error and the double penalty (2026-11-13; D27)

* VRMSE rewards smooth predictions (a displaced sharp plume is penalised twice). TFNO is the smoothest model:
  median predicted / true kinetic energy between k_x = 25 and 100 after 30 steps is 0.16 at 1 h and 0.11 at 4 h
  (median over regimes, mean over seeds; CNextU-Net 1.35 / 1.34, AViT 29 / 16). So TFNO's rollout lead at 1 h
  (60% of rollouts below VRMSE 1, against 34%) is partly a reward for smoothness. The mid-project report names this only in the Revised Plan
  (owner, 2026-11-13: report it with the correlation results in the final report).
* Thresholds: 1 = the target's mean; ~1.41 = a realistic field with no correlation (displaced plumes);
  2 and 5 = breakdown. Persistence at step 30 from frames 80 / 140 (0.86 / 0.54) implies r ~ 0.63 / 0.85.
* Correlation and high-correlation time added to the evaluation code as an opt-in (`--correlation`, D27; owner:
  not a default run, to be decided for the final report); not run on HPC3. The report's question on it is
  commented out by the owner.

### Training curves (`outputs/findings/training_curves_train_f010.{pdf,png}`)

* CNextU-Net: training loss falls steadily to ~0.003 at 4 h. Validation VRMSE rises from 0.48–0.55 at 30 min
  to 1.04 / 0.77 at 1 h, then falls to 0.17–0.18 by 3.5 h. The 1 h checkpoint is taken while the learning
  rate is still high, so it is a mid-schedule checkpoint of a 4 h run, not a 1 h-budget run.
* TFNO: training loss plateaus at ~0.013 after ~1.5 h; validation improves slowly to 0.31–0.33.
* AViT: training loss falls from ~0.0062 at 1 h to ~0.0031 at 4 h. Validation falls from 0.47 / 0.42 at
  1 h to 0.161 / 0.167 at 4 h, with bumps at 1.5 h and 2.5 h (seed 1) while the learning rate is still high.
* The two seeds agree closely in training loss for every model. Validation differs more at 1 h than at 4 h.

### Test results, all six 10% runs (2026-11-11; `outputs/tables/`, `rbbench aggregate`)

All 12 checkpoints verified (cohort sha256 0e6dc760…, 34,300 one-step windows, 525 rollouts, physics audit
passed). Evaluation passes: CNextU-Net 50–55 min, TFNO 32 min, AViT 19–21 min (both checkpoints per pass).

One-step VRMSE, mean ± std over seeds (physical fields: all / onset / developed; paper protocol):

| Model | 4 h | 1 h |
|---|---|---|
| CNextU-Net | 0.136±0.006 / 0.387 / **0.050**; 0.349 | 0.728±0.176 / 2.618 / 0.081; 2.345 |
| TFNO | 0.209±0.001 / 0.502 / 0.109; 0.488 | 0.473±0.078 / 1.505 / 0.120; 1.362 |
| AViT | **0.134**±0.001 / **0.308** / 0.075; **0.298** | 0.394±0.036 / 1.299 / 0.085; 1.171 |

References (all / onset / developed; paper protocol): released CNextU-Net 0.224 / 0.766 / 0.038; 0.669;
released TFNO 0.300 / 0.623 / 0.190; 0.663; persistence 0.199 / 0.121 / 0.226; 0.202.

Rollouts (4 h, seed mean): VRMSE after 30 steps from frames 20 / 80 / 140; share below 1 / 2 / 5 after 30 steps;
paper protocol windows 6–12 / 13–30 (normalised):
* CNextU-Net 1.78 / 0.53 / 0.40; 0.89 / 0.94 / 0.98; 15 / 30.
* TFNO 1.79 / 0.59 / 0.45; 0.75 / 0.85 / 0.91; 51 / 77.
* AViT 5.42 / 0.80 / 0.65; 0.63 / 0.80 / 0.87; 75 / 167.
* Persistence 0.68 / 0.86 / 0.54; 0.94 / 1.00 / 1.00; 0.27 / 0.50. Released CNextU-Net 36 / 35, TFNO 142 / 169.

Spectra (4 h, median over regimes of predicted/true by band, steps 1 / 10 / 30):
* CNextU-Net: large 1.00 / 0.98 / 1.02, middle 0.96 / 1.05 / 1.15, small 21 / 26 / 29.
* TFNO: large 1.00 / 0.97 / 0.89, middle 0.40 / 0.24 / 0.12, small 1.0 / 2.8 / 1.2. It is too smooth,
  consistent with its Fourier cutoff. Correction (2026-11-13): the kept modes are n = -8..7 in x (|k_x| <= 12.6), not 16 per direction (k_x ≲ 25); see "Why TFNO trails the other two".
* AViT: large 1.00 / 0.82 / 0.84, middle 1.06 / 3.5 / 5.4, small 24 / 390 / 731. Energy accumulates over the
  rollout. Local peaks at the patch-grid wavenumbers were checked and are not clear, so no cause is claimed.
* Per wavenumber (median over the 35 regimes and both seeds of predicted/true, steps 1, 10, 30; quoted in the
  report because its spectra figure is per k_x, and the band medians above smooth over the extremes):
  * CNextU-Net: 0.80–1.57 below k_x = 100; 190–530 at the highest wavenumbers.
  * TFNO: between k_x ≈ 25 and 100 it falls to 0.33 after one step and 0.09 after 30; 9–50 at the highest.
  * AViT: 0.97–1.34 below k_x = 100 after one step, but 0.55–21 after 30; about 5×10^4 at the highest.
  * The spectrum is computed from velocity (u, w), the snapshots show buoyancy; the two are related but not the
    same measurement. It is a complementary diagnostic, not the paper's binned spectral error.

Speed and memory: steps in 4 h 12.1k / 26.3k / 75.0k; peak training memory (allocated) 60.9 / 48.6 / 8.8 GB;
inference 8.3 / 4.4 / 5.4 ms per step, 249 / 135 / 163 ms per 30-step rollout (A100, batch 1).

Findings:
* After 4 h, CNextU-Net is best in developed convection and in rollouts. AViT matches it over all windows but
  degrades fastest. TFNO is too smooth.
* At 1 h the order flips: AViT and TFNO lead, and CNextU-Net's 1 h checkpoint is far from converged.
* Across seeds, the standard deviation of the all-window VRMSE is at most 0.006 at 4 h and up to 0.18 at 1 h
  (CNextU-Net 0.85 and 0.60).
* Our TFNO, with its Fourier layers, beats the released per-pixel TFNO everywhere.

Error by Rayleigh number and heat transport (2026-11-12; report Section 5 "Additional Analysis", `fig_by_rayleigh`):
* One-step developed VRMSE by Ra = 1e6 → 1e10 (4 h): CNextU-Net 0.016 / 0.020 / 0.036 / 0.066 / 0.111; TFNO 0.042 → 0.191;
  AViT 0.016 → 0.154; persistence 0.098 → 0.351. The released CNextU-Net (100%) is 0.018 / 0.017 / 0.025 / 0.045 /
  0.085. It matches ours at low Ra, and its advantage is confined to high Ra.
* VRMSE after 30 steps (starts 80, 140): CNextU-Net 0.35 → 0.59 and TFNO 0.47 → 0.62, both below persistence
  (0.66 → 0.77) at every Ra. AViT is 0.81 / 0.73 / 0.69 / 0.68 / 0.71: worse than persistence up to Ra 1e8.
* Fraction of rollouts below VRMSE 1 (all starts) rises with Ra: CNextU-Net 0.67 → 0.98, persistence 0.90 → 0.96.
  This fits a later onset at low Ra.
* Nusselt number: Nu = 1 + sqrt(Ra·Pr)·<w b> (κ = (Ra Pr)^-1/2, Ly = Δb = 1), computed per frame by
  `metrics.physics.nusselt`.
  * The instantaneous true Nu one step after frame 80 ranges from −249 to 1,363 across test trajectories, so mean
    relative errors are meaningless. Use medians and the Nu averaged over each 30-step rollout.
  * Developed starts (80, 140), 4 h: step-1 median |rel| CNextU-Net 0.020, AViT 0.037, TFNO 0.072, persistence 0.076.
  * Nu averaged over the 30-step rollout, median |rel| (signed): CNextU-Net 0.485 (−0.015), TFNO 0.196 (+0.064),
    AViT 0.275 (−0.167), persistence 0.267 (+0.023).
  * By Ra, CNextU-Net's averaged-Nu |rel| is 0.19 / 0.33 / 0.62 / 0.87 / 1.00. AViT's signed error is −0.11 / −0.08 /
    −0.13 / −0.18 / −0.43, so it predicts too little heat transport at every Ra.
  * 1 h: CNextU-Net averaged-Nu signed error is +5.45, about 6× the true heat transport.
  * Interpretation (hypothesis): CNextU-Net's excess small-scale energy may create spurious w·b correlation,
    amplified by sqrt(Ra·Pr) ≈ 3e4–3e5 at Ra 1e10.

Field-wise VRMSE (2026-11-12; physical fields, seed mean, from the evaluation parquets; report Table "Field-wise"):
* Developed convection, one step (4 h): CNextU-Net b 0.092, p 0.024, u 0.039, w 0.044. TFNO 0.170 / 0.054 / 0.096 /
  0.116. AViT 0.119 / 0.039 / 0.061 / 0.080. Buoyancy is the hardest field for every model.
* Onset, one step (4 h): velocity dominates (CNextU-Net u 0.863, w 0.639), while b and p are small. On buoyancy
  all three beat persistence even during onset (0.031–0.045 against 0.066); CNextU-Net and AViT also do on
  pressure (persistence 0.014). So the onset deficit against persistence is a velocity effect: near-zero velocity
  variance magnifies relative error. The released CNextU-Net shows the same pattern (onset u 1.47, w 1.56).
* After 30 steps from frames 80 and 140 (4 h): CNextU-Net (0.384 / 0.293 / 0.598 / 0.584) and TFNO stay below
  persistence (0.531 / 0.408 / 0.934 / 0.916) on every field. AViT is worse on u (1.059), about level on p and w,
  and better only on b.
* 1 h: CNextU-Net's all-window error is almost entirely onset velocity (u 6.83). In developed flow it is best or
  tied on b, p and w.

Qualifications from the plausibility review (2026-11-12, in the report):
* Batch-1 latency is overhead-bound. Forward pass per sample in a batch of 64 (training profile, fp32, with
  gradient tracking; `outputs/pilots/feasibility.csv`): AViT 0.89 ms, TFNO 3.15 ms, CNextU-Net 6.74 ms. So AViT
  is the cheapest for batched forecasts (3.5× cheaper than TFNO, 7.6× cheaper than CNextU-Net). TFNO is the fastest
  only at batch 1.
* bf16 vs fp32 at batch 64, GPU time per training step (forward + backward + optimizer):
  * CNextU-Net 1.172 → 0.708 s (1.66×); its memory 58.7 → 34.5 GB allocated.
  * AViT 0.180 → 0.083 s (2.17×).
  * TFNO cannot run in bf16 (D8). Training everything in fp32 therefore favours TFNO.
* The released CNextU-Net (12 h on an H100) probably never annealed. Our estimate: our A100 rate of 54 samples/s,
  with an H100 at most 3× faster, gives ≤ 7.0 M samples in 12 h. At 274,400 windows per epoch that is ≤ ~25 of
  the 200 scheduled epochs. With 5 warmup epochs and a cosine to 0.1·lr over 200, the learning rate at epoch 25
  is still ~98% of peak. So the 1.3× gap to our 10% / 4 h model is not a data-scaling estimate. This is an
  estimate; the model card does not give the epoch count.
* One 10% subset is shared by every seed and model (`src/rbbench/subsets.py`), so the seed spread excludes the
  effect of which trajectories were drawn. Optional: a second subset draw, one run per model, ~25 allocated GPU-h.

With only 1 h of training (the 4 h runs' 1 h checkpoints; report section 4, Tables 4–5):
* One step: AViT is best over all windows (0.394 vs TFNO 0.473, CNextU-Net 0.728) and in onset (1.30). In developed
  convection CNextU-Net (0.081) and AViT (0.085) are close, and TFNO trails (0.120).
* Rollouts: TFNO is most stable.
  * VRMSE after 30 steps from frame 20 / 80 / 140: TFNO 2.67 / 0.90 / 0.78, CNextU-Net 3.60 / 1.09 / 1.04, AViT
    4.67 / 1.11 / 0.98.
  * Fraction staying below 1 / 2 / 5 through step 30: TFNO 0.60 / 0.77 / 0.86, CNextU-Net 0.34 / 0.74 / 0.79, AViT
    0.34 / 0.74 / 0.83.
  * Paper protocol, steps 6–12 / 13–30: TFNO 81 / 116, AViT 129 / 184, CNextU-Net 202 / 148.
* From developed starts (80, 140), mean VRMSE per step stays below persistence's for the first 21 steps (TFNO), 14
  (CNextU-Net) and 12 (AViT). At 4 h, CNextU-Net and TFNO stay below for all 30 steps and AViT through step 25.
  After 30 steps at 1 h no model beats persistence.
* Seed spread is largest for CNextU-Net: all-window 0.85 vs 0.60. One seed has 0% of rollouts below VRMSE 1, the
  other 69% (TFNO 67 / 53%, AViT 41 / 26%).
* With 1 h: AViT for one-step predictions, TFNO for multi-step forecasts.

Accuracy against cost: the project's aim, "useful under limited data and compute" (owner 2026-11-12, report
reframed). Source: `fig_accuracy_cost`, from `scripts/report_figures.py`.
* Returns on training time, developed one-step VRMSE from 1 h to 4 h (seed means):
  * CNextU-Net 0.081 → 0.050 (−38%).
  * AViT 0.085 → 0.075 (−12%).
  * TFNO 0.120 → 0.109 (−9%).
  * At 1 h CNextU-Net and AViT are close. The 1 h points are checkpoints of the 4 h schedule.
* Data efficiency: at 10% data and 4 h on an A100, CNextU-Net's developed error is 1.3× the released full-data model's
  (0.050 vs 0.038; the released model trained 12 h on an H100).
* Cost to train (GPU time held per 4 h run): CNextU-Net 5.2–6.0 h, TFNO 6.9–7.1 h, AViT 11.1–12.2 h. AViT is the
  most GPU-efficient but storage-bound.
* Cost to use (batch 1, fp32, A100, input already on the GPU, 10 warm-ups, 50 timed steps):
  * Per step: 8.3 / 4.4 / 5.4 ms (CNextU-Net / TFNO / AViT).
  * Per 30-step rollout: 249 / 135 / 163 ms.
  * Peak allocated memory: 0.31 / 0.44 / 0.23 GB.
  * The most accurate model is 1.8× slower than the fastest.
* Negative result: averaged over the rollouts from frames 80 and 140, AViT's VRMSE after 30 steps (0.72) is no better
  than persistence's (0.70). CNextU-Net 0.47, TFNO 0.52.
* Context, not a comparison: The Well's dataset card (e63dec8) gives "Approximate time to generate the data: per
  input parameter from ~6,000s to ~50,000s", total ~60 h, on "12 nodes of 64 CPU cores with 8 processes per node".
  It also gives a simulation time-step of 0.25 over 0–50, so a 30-step forecast covers 7.5 time units. The
  parallel layout per trajectory is not stated, so a per-forecast solver cost needs our own solver baseline (D25).

Flow snapshots (`fig_snapshots_buoyancy_*`, `scripts/visualize_rollouts.py`, job 59482062 on the free CPU
partition; seed 0, 4 h, from frame 80):
* At Ra = 1e8 CNextU-Net follows the true plumes for 30 steps.
* TFNO blurs the plumes and builds a spurious warm layer along the bottom wall.
* AViT shows rectangular artifacts at the size of its 16×16-pixel patches by step 12, consistent with its
  middle- and small-scale energy gain.
* At Ra = 1e10 all three miss the finest structures; CNextU-Net keeps the large-scale plume pattern.

### Released CNextU-Net through the study evaluation (2026-11-13; `eval-baseline --released cnext_unet`)

`outputs/baselines/released/cnext_unet/evaluations/`, code 41ec708 (no correlation columns; D27 code not yet
pushed). Complete: 525 rollouts, 34,300 one-step windows, cohort sha256 matches `tasks/eval_cohort.json`, physics
audit passed, eval config identical to persistence's; checkpoint `polymathic-ai/UNetConvNext-rayleigh_benard` at
c5fa0f7a, sha256 4d02a86e…. One evaluation pass: 1,057 s wall (0.29 GPU-h).

* Consistency: one-step all-window VRMSE 0.2238, equal to the pipeline check's; frame-0 rollouts 36.1 / 34.7.
* Study rollouts (physical-field VRMSE, Table 4 of the report): after 30 steps from frames 20 / 80 / 140:
  1.65 / 0.63 / 0.51; fraction of the 525 rollouts staying below VRMSE 1 / 2 / 5 through step 30:
  0.77 / 0.82 / 0.90 (independently recomputed from `rollout_na.parquet`: identical).
* Per field after 30 steps from frames 80 and 140: b 0.505, p 0.366, u 0.713, w 0.697 (mean 0.57).
* Finding: the released model (100% data, 12 h on an H100) is better one step ahead in developed convection
  than our 10% / 4 h CNextU-Net (0.038 vs 0.050) but less stable over rollouts: after 30 steps from frames 80 /
  140 it is at 0.63 / 0.51 against ours 0.53 / 0.40, and 77% of its rollouts stay below VRMSE 1 against 89%. From
  developed flow it stays below persistence (0.86 / 0.54), narrowly from frame 140. The two runs differ in data,
  schedule (the released one was not annealed: learning rate ~98% of peak when it stopped, Appendix B) and
  hardware, so the cause is not identified.

### Why TFNO trails the other two (analysis, 2026-11-13; owner question)

Test one-step VRMSE (physical, 10%): TFNO 0.209 at 4 h vs 0.136 CNextU-Net and 0.134 AViT; developed 0.109 vs
0.050 / 0.075. Gain from 1 h to 4 h in developed convection: TFNO 9%, CNextU-Net 38%, AViT 11%.

* **TFNO hits a ceiling early.** The dedicated 1 h TFNO runs reach short-validation 0.327 / 0.304, the same as the
  4 h runs (0.310 / 0.325), and the 20-minute search run at 1e-3 reached 0.302 (different 512-window sample).
  TFNO also took more optimizer steps than CNextU-Net (61 vs 28 epochs in 4 h). So more training time does not help.
  The limit is the model, not the budget.
* **Its Fourier layers see only coarse scales.** The published Well configuration (`modes1 = modes2 = 16`) keeps,
  per Fourier layer, k_x in [-8, 7] of 512 points and k_y in [0, 8] of 128 (`SpectralConv.n_modes` = [16, 9],
  checked on the pinned neuraloperator 0.3.0; input laid out (B, C, x = 512, y = 128)). The shortest wave
  the layers mix is 64 px in x and 16 rows in y. Finer scales pass only through the pointwise (1 x 1) skip
  path and the pointwise nonlinearity, which cannot move a structure sideways.
* **But the one-step change lives at fine scales.** Data: the two saved snapshots (test, Pr = 1, frame 80,
  Ra = 1e8 and 1e10, 4 h seed-0 models, `outputs/visuals/*.npz`). The split uses exactly the kept modes (k_x index
  -8..7, k_y 0..8) and one-sided rfft energy. Share of the true one-step change (next frame minus last input) above
  that cutoff:
  * buoyancy 88% / 95%, w 87% / 87%, u 50% / 65%, pressure 37% / 51%;
  * the state itself is mostly coarse: 5–18% for p, u and w, and 26% / 45% for b.
* **TFNO's error is at those scales.** Error energy at step 1 relative to persistence's total, below | above the
  cutoff:
  * Buoyancy at Ra = 1e8: persistence 0.119 | 0.881, CNextU-Net 0.002 | 0.034, AViT 0.008 | 0.078, TFNO
    0.032 | 0.384.
  * Buoyancy at Ra = 1e10: persistence 0.055 | 0.945, CNextU-Net 0.002 | 0.243, AViT 0.008 | 0.293, TFNO
    0.016 | 0.472.
  * Of persistence's fine-scale buoyancy error, TFNO removes 56% / 50%, AViT 91% / 69% and CNextU-Net 96% / 74%.
    For w: TFNO 71% / 62%, CNextU-Net 99% / 92%.
  * TFNO's coarse-scale error is also 10–25x CNextU-Net's, so the cutoff is not the whole story.
  * (A first pass with |k_x| <= 8 and no one-sided weighting gave nearly the same numbers.)
* **Walls are not the main one-step problem.** TFNO's spectral path treats y as periodic (no domain padding), so the
  hot bottom and cold top wrap onto each other. At step 1, its buoyancy error near the walls (8 rows) relative to
  the interior is in line with the other models. The warm bottom layer seen in its snapshots grows during
  rollouts, so the walls may matter there.
* **Not the paper-era bug.** Our TFNO runs its Fourier layers (pinned commit after the fix). In developed
  convection it scores 0.109 normalised vs persistence 0.226 and the released, bugged TFNO 0.190.
* Consistent with the smoothing already reported: TFNO's spectral-energy ratio at k_x 25–100 falls from 0.16 at
  1 h to 0.11 at 4 h. Mean-squared-error training favours blurring what the model cannot place.
* Caveats: the scale split uses 2 snapshots (one start, step 1), so it is illustrative. The other candidate causes
  are not separated: the learning rate (1e-3 was the top of the grid and TFNO was still improving) and the
  parameter budget (mostly spent on 16 x 9 modes per layer).
* Possible checks, none run (they need owner approval; any training is an extension):
  1. The scale split over the whole test cohort (evaluation only).
  2. A 1 h TFNO at 10% with more modes (e.g. 64 x 64) and/or y domain padding. One hour is enough, since TFNO
     saturates by then; about 1.1–1.4 h held, roughly 50–60 SU paid, by the dedicated 1 h runs. More modes add
     parameters, so it breaks parameter matching (D3) unless hidden width or Tucker rank is reduced.

### Dedicated 1 h runs at 10% data (array 59487190, 2026-11-11/12; D6)

**Not used in the reports (owner, 2026-11-12):** the 1 h results are the 4 h runs' checkpoints after 1 h (D6).
Their cost stays in the ledger.

Same recipe as the 4 h runs, with the cosine ending at 1 h. All six ran in one attempt on the paid partition and
reached 1.000 h of GPU training, with the learning rate at ~0 at the end. Data waits were small this time
(0.04–0.34 h); wall time per run was 1.09–1.44 h (~305 SU in all).

| Short validation VRMSE (seed 0 / 1) | dedicated 1 h run | 1 h checkpoint of the 4 h run | 4 h run |
|---|---|---|---|
| CNextU-Net | 0.327 / 0.324 | 1.043 / 0.772 | 0.167 / 0.178 |
| TFNO | 0.327 / 0.304 | 0.508 / 0.524 | 0.310 / 0.325 |
| AViT | 0.219 / 0.221 | 0.468 / 0.418 | 0.161 / 0.167 |

* Letting the schedule finish matters. The dedicated 1 h runs beat the 4 h runs' 1 h checkpoints by 1.6–3x. A
  1 h TFNO run is as good as its 4 h run on this sample.
* The seeds agree within 0.02, unlike the 1 h checkpoints.
* Validation only (64 windows); the test evaluation is next.

### Model architectures and training recipe

Full tables in `docs/architectures.md`. In short: all three are The Well's implementations at `e63dec8`, from
random initialisation, 18.6–19.3M parameters, 16 input channels (4 frames × 4 fields) → 4 output channels.
* Activation: GELU in all three. Normalisation: LayerNorm (CNextU-Net; plus an L2 normalisation before each
  resampling), none (TFNO), GroupNorm and LayerNorm with QK-norm (AViT).
* Optimizer: AdamW (0.9, 0.999), weight decay 1e-4, no clipping, MSE in normalised units, batch 64, fp32: as
  The Well's code. Learning rate 1e-3 for all (our search) where the paper used 5e-4 / 1e-4; warmup then cosine
  to 0 over the 4 h clock where the paper decays to 0.1 · lr over 200 epochs and stops at 12 h.
* Same as the released checkpoints: CNextU-Net in every respect; TFNO in configuration but not in forward pass
  (the paper's and the released TFNO skipped its Fourier layers, ours runs them; D20); AViT has no released
  `rayleigh_benard` checkpoint and is widened 384 → 432 (D3).

### Evaluation protocol for the mid-project report (owner, 2026-11-10)

* Each run is scored at its 1 h and 4 h checkpoints on all 175 test trajectories in two ways:
  1. **The paper's protocol** (The Well, Tables 2 and 3): one-step VRMSE in normalised units on every test
     window (34,300), and a 30-step rollout from frame 0 of every trajectory, averaged over steps 6–12 and
     13–30. `tables/paper_protocol.csv` sets our runs (mean ± std over two seeds) beside the published value
     and the released checkpoint scored by our code.
  2. **The study's protocol:** one-step VRMSE in physical units, and rollouts from frames 20, 80 and 140
     (convection onset, developed, late; D15), each 30 steps, with the failure horizon, Nusselt number and
     kinetic-energy spectra.
* The mid-project numbers come from 10% data and 4 h budgets, so they are not a replication of the paper
  (which trained on 100% data for longer, at 5e-4 / 1e-4). The owner will make like-for-like comparisons
  later.
* AViT is not among the paper's `rayleigh_benard` baselines (FNO, TFNO, U-net, CNextU-net), so it has no
  published reference.

### First test results: CNextU-Net 10% seed 0 and persistence (2026-11-11)

Jobs 59428461 (row 0, both checkpoints, 55 min) and 59428462 (persistence, 9.5 min), paid `gpu` partition,
commit 4c0d3a8, cohort sha256 0e6dc760…; 34,300 one-step windows and 525 rollouts (175 × 3 starts) each.
Persistence predicts the last input frame. The released checkpoint was scored on the same windows by
`eval-released` (job 59407152). The other five runs are not evaluated yet.

One-step VRMSE on every test window:

| Model | Physical units (ours) | Normalised units (paper's protocol) |
|---|---|---|
| CNextU-Net 10%, 1 h checkpoint | 0.852 | 2.768 |
| CNextU-Net 10%, 4 h checkpoint | **0.131** | 0.334 |
| Released CNextU-Net (paper, 100% data) | 0.224 | 0.669 (published 0.670) |
| Persistence | 0.199 | **0.202** |

The same, by start frame (physical units; normalised units agree from frame 50 on):

| Start frames | 0–9 | 10–19 | 20–29 | 30–39 | 40–49 | 50–99 | 100–195 | median |
|---|---|---|---|---|---|---|---|---|
| CNextU-Net 10%, 4 h | 0.745 | 0.569 | 0.320 | 0.134 | 0.076 | 0.063 | 0.043 | 0.048 |
| Released CNextU-Net | 1.570 | 1.274 | 0.673 | 0.228 | 0.084 | **0.048** | **0.033** | **0.034** |
| Persistence | **0.022** | **0.086** | **0.133** | 0.158 | 0.204 | 0.270 | 0.203 | 0.174 |

* **The mean over all windows mixes two regimes, so "our 10% model beats the paper's" would be a wrong
  reading.** Our model's lower mean comes from the first 50 frames, where the fluid is nearly still and every
  model's velocity error is large. From frame 50 on, the released checkpoint (100% data, trained longer) is
  ~25% better (0.048 vs 0.063; 0.033 vs 0.043), and its median is lower. That is the expected order, and it
  also argues against any leakage, which would make ours better everywhere.
* Persistence beats both models during convection onset (frames 0–29) and loses by 3–6× from frame 40 on.
* The released TFNO is barely better than persistence from frame 50 on (0.17–0.26 against 0.20–0.30;
  `released_one_step_by_frame_test`). This fits D20: its paper-era forward pass skips the FNO blocks, so it
  acts as a per-pixel map of the last frames.
  Under the paper's protocol (normalised, all windows) persistence (0.202) beats our model (0.334) and the
  paper's released model (0.669).
* From frame 50 on, error grows ~7× with Rayleigh number: ours 0.015 / 0.019 / 0.036 / 0.067 / 0.112 for
  Ra = 1e6 … 1e10 (released 0.018 / 0.017 / 0.025 / 0.045 / 0.085; persistence 0.098 … 0.351).
* The 1 h checkpoint is worse than persistence overall (0.852): 6.6 on frames 0–9, 0.07–0.11 from frame 50.
  It is a mid-schedule checkpoint (high learning rate), as the training curves showed.

Rollouts from frame 0, the paper's Table 3 (mean VRMSE over steps 6–12 / 13–30, 175 trajectories):

| Model | Normalised (paper's protocol) | Physical |
|---|---|---|
| CNextU-Net 10%, 1 h | 244 / 186 | 60.7 / 72.2 |
| CNextU-Net 10%, 4 h | 14.0 / 28.6 | 3.8 / 13.6 |
| Released CNextU-Net | 36.1 / 34.7 | 9.3 / 16.5 |
| Released TFNO | 142 / 169 | 37.1 / 73.9 |
| Persistence | **0.27 / 0.50** | **0.14 / 0.40** |
| Paper (Table 3) | > 10 / > 10 | not reported |

* Our 4 h model also lands in the paper's "> 10" range under its protocol. Persistence stays below 1: the
  frame-0 protocol scores the onset, where copying the input is nearly exact.

Rollouts from the study's starts (D15), 30 steps, VRMSE (physical) at steps 1 / 6 / 12 / 30:

| Start | CNextU-Net 10%, 4 h | Persistence |
|---|---|---|
| 20 (onset) | 0.434 / 0.700 / 0.985 / 1.719 | **0.118 / 0.378 / 0.499 / 0.677** |
| 80 (developed) | **0.059 / 0.167 / 0.298 / 0.530** | 0.270 / 0.641 / 0.777 / 0.856 |
| 140 (late) | **0.041 / 0.124 / 0.222 / 0.399** | 0.199 / 0.440 / 0.522 / 0.539 |

* Starts 80 and 140: the model beats persistence at every step to 30. Start 20: persistence wins throughout.
* Share of rollouts still below the error threshold at step 30 (all starts; the primary threshold, D16, is
  still to be chosen on validation): threshold 1: 4 h 0.89, 1 h 0.002 (Kaplan–Meier median 17 steps),
  persistence 0.94; threshold 2: 0.94 / 0.72 / 1.00; threshold 5: 0.99 / 0.78 / 1.00.
* Log spectral error at steps 1 / 10 / 30: 4 h 0.80 / 1.12 / 1.32; persistence 0.14 / 0.63 / 1.45.
* The model puts too much energy in the smallest scales, not too little
  (`eval_spectra_ratio_4h_test`). Below k_x ≈ 100 (wavenumber index < 64) its spectrum matches the truth
  within a few percent at every step. Above that, the median ratio predicted / true grows to ~50 at step 1
  and ~300–500 by step 30, spread over 35 regimes. At the Nyquist mode the data hold almost no energy, and
  the ratio is ~10^10.
* The log spectral error averages |log10 ratio| over all 255 bins with equal weight, so these near-empty
  high-wavenumber bins dominate it. The figure, or a band-limited version of the metric, is the better
  summary. The metric itself stays unchanged (hashed `eval`; D15).
* Nusselt relative error (mean) at steps 1 / 30: 4 h 0.27 / 2.62, persistence 0.20 / 1.27.
* Latency (A100, batch 1): 8.3 ms per step, 249 ms per 30-step rollout, 2.5 GB reserved.

## 4. Compute and cost

* RCIC rates: paid partitions charge 32 SU per GPU-hour plus 1 SU per core-hour of wall time (40 SU/h for a
  training job with 8 cores); free partitions cost nothing but can be preempted.
* Account: the class allocation `eecs195221_class_gpu` (31,530 of 33,000 SU left on 2026-11-09, shared by the
  class), approved by the owner on 2026-11-09. The personal account `skose` has 1,000 SU.
* **Final for the 10% study (`sacct`, 2026-11-11 12:41):** 2,160 SU billed and 72.6 GPU-hours in all; the evaluations cost 4.2 GPU-hours and 169 SU (7 jobs; queue waits 1–3 h for the last five). The visualisation job ran on the free CPU partition.
  * Paid/free split of the 72.6 GPU-hours: 54.2 on the paid partition (billed 2,160 SU: 40 SU per allocated hour
    for jobs with 8 cores, 36 for the 4-core pipeline check) and 18.3 on free-gpu (not billed). So 72.6 × 40 does
    not equal 2,160. CNextU-Net's first 10% attempts ran on free-gpu, so its SU per run covers 4.8 h of its
    5.2–6.0 h.
  * Memory: 64.8 / 56.9 / 8.9 GB is what PyTorch reserved at peak; 60.9 / 48.6 / 8.8 GB is what tensors
    allocated. Report both with labels.
* **Billed (from `sacct`, 2026-11-11 09:47, `outputs/findings/sacct_jobs.csv`, `sacct_summary.csv`,
  `compute_timeline`):** 2,059 SU on the paid partition, 70 GPU-hours in all (hours with a GPU allocated).
  Billing = `billing` × elapsed hours, `billing` = 40 for 1 GPU + 8 cores (36 for 1 GPU + 4 cores).

  | Purpose | Partition | Jobs | GPU-hours | SU billed | Queue wait, median / max |
  |---|---|---|---|---|---|
  | 10% runs | gpu (paid) | 9 | 47.7 | 1,907 | 2.8 h / 12.4 h |
  | 10% runs (first attempts) | free-gpu | 10 | 2.2 | 0 | 1.7 h / 2.2 h |
  | Evaluation (row 0, persistence; one running) | gpu | 4 | 1.7 | 67 | 14.0 h / 14.9 h |
  | Pipeline check | gpu | 1 | 2.3 | 84 | 5.4 h |
  | Pipeline check | free-gpu | 4 | 3.2 | 0 | 0.2 h |
  | Learning-rate search | free-gpu | 16 | 9.3 | 0 | 2.4 h / 6.8 h |
  | First replication try (stopped, D23) | free-gpu | 2 | 2.7 | 0 | 1.0 h / 1.9 h |
  | Profiling, environment checks | free-gpu | 4 | 0.9 | 0 | 0.2 h |
  | Data download, audit, subsets, setup | free (CPU) | 17 | 0 | 0 | ~0 |

* My earlier estimates from the run logs (~2,020 SU) were within 2% of the billed value.
* Queue waits on the paid partition are long: the AViT resubmission waited 8.5 h and 12.4 h, the evaluations
  ~14 h (8 A100s shared with other users). Waiting in the queue costs no SUs but sets the schedule.
* Waiting for `/pub` is charged as wall time: the 10% runs trained 24 GPU-hours but held 50 GPU-hours.
* Free-gpu work cost no SUs but lost time to preemption (6 tasks), queueing and refused starts.
* To finish the 10% study: four more evaluations, ~40 SU each.

## 5. Incidents and lessons

| Date | What happened | Effect | Fix or lesson |
|---|---|---|---|
| 11-07 | conda downloads into `/pub` came back empty | env build failed | package cache on node-local disk (`setup_env.sh`) |
| 11-07 | TFNO under bf16: `torch.fft.rfftn` has no bf16 | 1 of 99 checks failed | TFNO fp32 only (D8) |
| 11-07 | dataset stores a uniform `dimensions/y`; values are on Chebyshev–Gauss nodes | physics checks failed | `physics.y_grid: gauss` (D18) |
| 11-07/08 | released TFNO scored ~10 | pipeline check mismatch | paper-era forward skipped the FNO blocks (D20) |
| 11-08 | upstream `WellDataset` reopens HDF5 per sample | training I/O-bound (5.75–47 s per step) | `PersistentWellDataset`, bitwise-identical samples (D23) |
| 11-08, 11-10 | `/pub` `Errno 70` on two nodes at once | killed LR-search tasks 2, 3 and AViT 10% runs | resume from `last_resume.pt` (every 15 min); a retry in the data reader would avoid the crash |
| 11-09 | `cluster/push.sh` ran while array tasks were starting | 5 tasks refused a dirty tree | do not push while array tasks are queued |
| 11-09 | free-gpu preemptions | 10% tasks 0, 1 and 4 cancelled (not requeued) | resubmit the indices; state was saved |
| 11-09 | free-gpu A100s planned for higher-priority jobs (`ReqNodeNotAvail`) | jobs waited for hours | moved to the paid `gpu` partition |
| 11-09 | pipeline check hit its 2 h limit; Python buffered stdout | test split not scored, log empty | 4 h limit, `PYTHONUNBUFFERED=1` |
| 11-21 | Dedalus setup job wrote `env/hpc3-dedalus-conda.yml` into the tree while 100% tasks were starting | 5 tasks refused a dirty tree (~50 SU) | snapshot committed; no repo-writing setup job while training can start |
| 11-21 | MPI_Init failed on free nodes with a qedr RoCE card (hpc3-14-*, hpc3-15-*): UCX `rc_verbs/qedr0` | 15 of 90 solver tasks did nothing (no SUs; free partition) | `UCX_TLS=self,sm,tcp` (one rank, one node) in `solver_cpu.sbatch`; rerun on the class partition (D31) |
| 11-22 | `/pub` `Errno 121 Remote I/O error` while saving TFNO 100% s0's checkpoint | attempt 1 died after 1.1 h | in-job restart (`run_with_restarts.sh`) resumed from step 4,322 and completed; ~25 min wall lost |
| 11-22 | `/pub` outage at 00:08 PST: Slurm could not open the jobs' output files | row 10 and the persistence UQ evaluation `FAILED 0:53` in 1 s, no log | a job without a log can have failed at launch: check `sacct` after `/pub` incidents; resubmit |
| 11-22 | same failure at 17:43:09 PST | UQ seed pairs 1-4 (59939381_1-4) `FAILED 0:53` in 0 s, no log; task 5 started 3 s later and completed | second launch failure in a day: check `sacct` for `0:53` after every submission; resubmit `--array=1-4` |
| 11-23 | figure helpers pooled a model's runs as seeds without a fraction filter | with the 100% runs evaluated, `findings.py`'s evaluation figures mixed 10% and 100% under a "10% data" label (no table affected; report figures not rerun) | `evaluated_runs(fraction=)`, per-fraction figures, `tests/test_findings_fractions.py` (section 11) |
| 11-22 | `/pub` write stalls of 10–22 min on every job at once (01:28, 02:03, 02:54, 04:19 PST) | 100% runs: up to 4,258 s of checkpoint time per run (22% of wall); 10% UQ runs: data waits | node-local data does not protect checkpoint writes; saving locally and copying in the background would (not implemented) |

## 6. Figures for the report

Final report (both fractions, onset per trajectory): `scripts/final_figures.py` → `reports/figures/final/`, indexed
in section 15. The rest of this section describes the mid-project figures and the exploratory ones.

The mid-project report uses `scripts/report_figures.py` (`reports/earlier_submissions/figures/fig_*.pdf`, rebuilt by
`reports/sync_figures.sh`): each figure drawn at its printed size (6.9 in text width, 7–8 pt text), one message
each, no titles inside, all models on shared axes where they are compared. The table below lists the exploratory
figures in `outputs/findings/`, which show everything.

Report figures: `fig_released_by_window` (pipeline check), `fig_loader` (data supply vs demand), `fig_training`
(loss and validation for all models; the learning-rate row of the exploratory figure is left out, the schedule
is described in the text), `fig_test_by_window` (ours vs released vs persistence), `fig_spectra` (one regime at
step 30, and predicted/true at steps 1 and 30), `fig_rollouts` (VRMSE vs rollout step from frames 80 and 140,
and the Kaplan–Meier fraction staying below VRMSE 1), `fig_accuracy_cost` (developed error against training
time, GPU time held per run, and inference time per 30-step forecast), `fig_snapshots_buoyancy_*` (after `visualize_cpu.sbatch`).

All are rebuilt by `.venv/bin/python scripts/findings.py` after `cluster/pull.sh`, as PDF (for LaTeX) and PNG,
into `outputs/findings/` unless another folder is named. The evaluation figures pick up each run as soon as
its evaluation is pulled.

| Milestone | Figure | What it shows |
|---|---|---|
| 1 Pipeline check | `released_one_step_by_frame_test` (and `_valid`) | released CNextU-Net and TFNO one-step VRMSE by window, both units, against persistence; all-window means beside the paper's |
| 1 | `released_paper_rollout_test` (and `_valid`) | released checkpoints rolled out from frame 0, the paper's Table 3, per field |
| 1 | `released_paper_rollout_by_ra_test` (and `_valid`) | the same, per trajectory, by Rayleigh number: "> 10" comes from low Ra |
| 2 Budgets | `profile_batch_size` | compute throughput and memory vs batch size, fp32 and bf16, four models |
| 2 | `data_loader_benchmark` | samples/s from `/pub` vs loader workers, against each model's demand |
| 2 | `outputs/lr_search/lr_search_val_vrmse`, `lr_search_training_loss` | learning-rate search (from `rbbench select-lr`) |
| 2 | `pilot_vs_actual_wall_time` | pilot predictions of wall time against the 10% runs |
| 2 | `data_wait_timeline_lr_search_f010` | data waits and crashes during the search |
| 2, 3 | `compute_timeline` | every GPU job from `sacct`: queue wait and run, by purpose, paid jobs outlined |
| 3 Training | `training_curves_<manifest>_f<fraction>` (`train_f010`, `train_f100`, `train_1h_f010`, `train_1h_f100`, `uq_f010`, `uq_f100`) | training loss, validation VRMSE and learning rate vs training hours |
| 3 | `time_breakdown_<manifest>_f<fraction>` | wall time per run: training, waiting for data, other; SU |
| 3 | `data_wait_timeline_<manifest>_f<fraction>` | cumulative data wait over UTC time, crashes and preemptions |
| 3 Evaluation | `eval_one_step_by_frame_test_{f010,f100}` | one-step VRMSE by window: ours 1 h / 4 h, released, persistence |
| 3 | `eval_rollout_by_start_{1h,4h}_test_{f010,f100}` | rollouts from frames 20 / 80 / 140 against persistence |
| 3 | `eval_paper_rollout_4h_test_{f010,f100}` | the paper's frame-0 rollouts: ours, released, persistence |
| 3 | `eval_spectra_4h_test_{f010,f100}` | spectra for one regime (top) and predicted / true over all regimes (bottom); smallest scales shaded |
| 3 | `snapshots_{buoyancy,velocity_y}_<rollout>`, `snapshots_buoyancy_error_<rollout>` | true flow beside each model's rollout at steps 1, 6, 12, 30 (needs `visualize_cpu.sbatch`) |
| Solver (D25) | `solver_vs_models_rollout_4h_test_{f010,f100}` | Dedalus at 512 × 128, 256 × 64, 128 × 32 against the models and persistence, same 105 rollouts |
| Solver | `solver_cost_accuracy_4h_test_{f010,f100}` | seconds per rollout against mean VRMSE, per start frame |
| 3 | `rbbench aggregate`: `figures/fig1_one_step_vrmse_vs_fraction`, `fig2_rollout_vrmse_vs_step`, `fig3_failure_survival`, `fig5_nusselt_rel_err_by_ra`, `fig6_ke_spectra`, `fig7_resources` | the study's summary figures (fig1: data scaling) |
| WP3 | `fraction_comparison.csv` | 10% against 100%, per run and checkpoint (section 11) |
| WP5 | `nusselt_by_rayleigh_{1h,4h}_test`, `nusselt_by_rayleigh.csv` | heat transport per Rayleigh number (section 12) |
| WP6 | `solver_matching_4h_test`, `solver_matching.csv`, `solver_comparison.csv` | solver grid matching (section 13) |
| WP8, WP9 | `uq/uq_calibration`, `uq/uq_variance_parts`, `uq/uq_rank_pit`, `uq/uq_conformal_width`, `uq/noise_robustness` and six tables | uncertainty and noise robustness (section 14) |

## 7. Open items

**Status 2026-11-23: none open.** The mid-project items below were closed as follows; the remaining choices for the
final report (what moves to appendices, whether correlation is reported) are the owner's, not open work.

* Evaluations of rows 1, 4, 5, 8, 9 and `aggregate`: done 2026-11-11 (section 3); all 24 core evaluations done
  2026-11-22 (section 10).
* `sacct`: final pull 2026-11-23, 146.4 GPU-hours and 5,111 SU for the project (section 15).
* Failure thresholds, 1 h checkpoints, onset split: decided 2026-11-11 (D16, D6, D26); the onset split became
  per trajectory (D28, D29; section 9).
* Numerical-solver baseline: done in its bounded design (D28, D29; sections 8 and 13).
* Candidate baselines without GPU training (linear extrapolation, climatology, DMD): dropped by the owner on
  2026-11-14, when the mid-project question became solver-only; the professors then asked for the bounded solver
  baseline (D28). Note kept for interpretation: a field held constant at
  the target's spatial mean scores VRMSE = sqrt((N-1)/N) ~ 1, so threshold 1 is the "mean only" level.
* Dataset size: 367 GB in decimal units (train 293.6, valid 36.7, test 36.7 GB; 10% subset ~29 GB). The dataset
  card's "342 GB" is 341.8 GiB. The report gives both.
* Revised plan: written in the check-in report and, after the professors' answers, in `docs/final_plan.md`.
* 100% runs: approved and run on the paid partition with node-local data (sections 10 and 11).
* Gate E rerun-hash check: passed 2026-11-23 (`tests/test_committed_subsets.py`).

## 8. Numerical-solver baseline (extension, owner request 2026-11-11; D25; end of the project)

* Question: how do the trained models compare with solving the PDE numerically, in accuracy and in run time?
* The data come from Dedalus, and the setup is Dedalus's own Rayleigh–Bénard example (same equations, boundary
  conditions, gauge, initial noise, output every 0.25). The stored 512 × 128 grid is Dedalus's grid at scale 1.
  So the solver can restart from the same frame the models see and predict the same 30 frames.
* Plan: 35 trajectories (one per regime) × starts 20 / 80 / 140 = 105 rollouts, at 512 × 128 (the data's
  resolution), 256 × 64 and 128 × 32; one CPU core each on the free partition (no SUs). Scored with the models'
  code; models compared on the same 105 rollouts.
* Expected: at 512 × 128 the solver reproduces the data up to float32 storage and step-sequence differences
  amplified by chaos (high Ra). The coarse runs show at what cost a solver matches the models' accuracy, the
  comparison McGreivy & Hakim (2024) recommend.
* Cost reference: The Well reports 6,000–50,000 s per 200-frame simulation (~60 h on 12 × 64 cores in all);
  30 frames is 15% of a simulation.
* Status (2026-11-11): code and tests done on the Mac (Dedalus itself is not installed there). The owner moved
  the runs to the end of the project, after the 100% runs; they are not part of the mid-project report. The HPC3
  env, self-test and runs are pending. Results go here.
* 2026-11-12 (owner): the mid-project report names the solver as a planned baseline (Setup, "Method and
  baselines"; Revised Plan) with the emphasis on the coarse grids, since at 512 x 128 it only measures the data's
  reproducibility limit. Still run after the 100% runs.
* Bounded design (D28, D29): Ra 1e6 / 1e8 / 1e10 at Pr 1, 5 test trajectories each (tasks 5-9 / 10-14 / 0-4), starts
  80 and 140, six grids; 30 rollouts per grid. Env and self-test passed (job 59905412).
* First runs (arrays 59907918-23, free partition, one core each, commit 9e56e06, 2026-11-21 17:59-18:52 PST).
  Stepping time per 30-frame rollout, median over the rollouts that finished (build time 1-11 s on top):

  | Grid | Ra 1e6 | Ra 1e8 | Ra 1e10 | Finished / diverged / MPI failure (of 30) |
  |---|---|---|---|---|
  | 512 x 128 | 290 s | 492 s | 1,267 s | 30 / 0 / 0 |
  | 384 x 96 | 149 s | 270 s | 528 s | 30 / 0 / 0 |
  | 256 x 64 | 60 s | 111 s | 175 s | 30 / 0 / 0 |
  | 192 x 48 | 35.6 s* | 56.8 s* (61 s) | 89.7 s* (63 s) | 30 / 0 / 0 (24 in the rerun) |
  | 128 x 32 | 13.5 s | 19.7 s | 26.8 s | 30 / 0 / 0 |
  | 64 x 16 | 3.9 s (2.7 s*) | 4.6 s | 6.5 s | 27 / 3 / 0 (6 in the rerun) |

  \* class-partition rerun (2026-11-22, below); in brackets, the first runs' value where both exist.

  * At 64 x 16 three of ten Ra = 1e10 rollouts diverged (task 0 both starts, task 1 from frame 80) after 28-29
    of 30 outputs: the CFL time step collapsed to ~1e-17 and the fields overflowed. The missing frames are scored
    as VRMSE inf (`solver_eval.score_frames`). The coarsest grid cannot hold Ra = 1e10.
  * Cost grows steeply with Ra at fine grids (512 x 128: 4.4x from Ra 1e6 to 1e10, through the CFL step).
  * The MPI failures are a node problem, not the solver: see the incident table (section 5). They rerun on the
    class partition (D31) with `UCX_TLS=self,sm,tcp`. Accuracy (scoring, grid matching with CNextU-Net) waits for
    the full set. The timings above come from mixed free-partition CPUs; each rollout file records its CPU model.
* Rerun of the 15 MPI failures (job 59920840, class `gpu` partition, `solver_cpu.sbatch` packed 8 side by side,
  commit 620fd64, 2026-11-22 10:27-10:31 PST): all 30 rollouts finished. Finished rollouts, the 3 divergences
  included, were skipped. **All 90 rollouts of the bounded design are done: 87 finished, 3 diverged (64 x 16,
  Ra = 1e10).**
  * 192 x 48 ran on hpc3-gpu-18-02 (Xeon Gold 6148, 2.4 GHz) in 3.8 min; 64 x 16 on hpc3-gpu-l54-09 (Xeon Gold
    6326, 2.9 GHz) in 0.2 min. About 5 SU for the two jobs (a GPU held idle in each).
  * The timings depend on the CPU and on how many rollouts share a node. Ra = 1e10 at 192 x 48 took 78-102 s
    eight side by side on the Gold 6148, against 63 s alone on a free node. Ra = 1e6 at 64 x 16 took 2.7 s on
    the Gold 6326, against 3.9 s. Up to ~1.4x either way, so report solver cost per grid with that spread. Each
    rollout records its CPU and `concurrent_rollouts`. The owner declined a uniform timing rerun (2026-11-21).
  * Next: score with `sbatch cluster/slurm/solver_score_cpu.sbatch` (writes `outputs/baselines/solver_<res>/`),
    then match grids against CNextU-Net (WP6).
* Scored (job 59921126, hpc3-gpu-18-02, commit 620fd64, 2026-11-22 10:46-10:48 PST; pulled 16:50): all six grids,
  15 trajectories and 30 rollouts each, cohort hash 0e6dc760, physics audit passed. Mean VRMSE at step 30: 512 x 128
  0.275, 384 x 96 0.280, 256 x 64 0.324, 192 x 48 0.373, 128 x 32 0.726; 64 x 16 inf (its 3 diverged rollouts).
  The 64 x 16 mean must be reported without them, or as a median. Grid matching against CNextU-Net (WP6) is next.

## 9. Onset per trajectory (D28, D29; final_plan WP4)

* Data: `rbbench onset-frames` (job 59905411, free CPU, commit e69e7e9). KE(t) of every validation and test
  trajectory is in `outputs/onset/ke_{valid,test}.csv`, and the crossing frames in `onset_{valid,test}.json`.
  No trajectory lacks a crossing.
* Proposed definition, fraction 0.5 of the developed mean (frames 150–199). t_on ranges 47–95, median 67, on both
  splits. The medians by Ra are flat (63–72).
* Check on validation, with the released CNextU-Net's per-window one-step errors (physical, from the pipeline
  check; no test data and no model of ours):
  * The released model's error is already at the developed level about 20 frames before t_on(0.5). Median VRMSE
    is 0.055 at 20 frames before, 0.033 at 10 before, 0.030 at t_on, 0.021 from 40 frames after.
  * Median VRMSE by the target frame's KE relative to the developed mean:
    * below 1e-4: 1.34;
    * 1e-4 to 1e-3: 0.22;
    * 1e-3 to 0.01: 0.10;
    * 0.01–0.03: 0.054;
    * 0.03–0.1: 0.039;
    * 0.1–0.2: 0.036;
    * 0.3 and above: 0.016–0.028.
  * The inflation is velocity only (u: 2.50 below 1e-4). Buoyancy is 0.007–0.009 in the nearly still phase,
    lower than in developed flow.
  * So the inflated phase is the nearly still fluid, KE below ~1–3% of the developed mean. 50% falls in the growth
    of convection, where the flow already has structure.
  * A small fraction also shows the expected physics: onset ends later at low Rayleigh numbers. Median t_on by
    fraction:
    * 0.03: 46 (Ra 1e6: 56, 1e10: 42);
    * 0.05: 49 (57 / 44);
    * 0.1: 52 (59 / 49);
    * 0.2: 57 (62 / 55).
  * At 0.5 the medians are flat (63–72).
* Splitting the released model's validation windows (onset mean / developed mean / onset share of windows / onset
  share of the all-window sum):
  * fixed 50: 0.807 / 0.038 / 25.5% / 87.8%;
  * t_on(0.25): 0.700 / 0.038 / 29.7% / 88.6%;
  * t_on(0.5): 0.620 / 0.037 / 33.8% / 89.6%;
  * t_on(0.75): 0.500 / 0.035 / 42.8% / 91.4%.
* **Decision (owner, 2026-11-21): fraction 0.1**, from the validation check above. Frame 50 stays as the check.
  The tables were recomputed on the Mac from the stored KE series (`rbbench onset-frames --from-ke outputs/onset
  --out-dir tasks`; the 0.25 / 0.5 / 0.75 frames came out identical to the HPC3 job's). They are committed as
  `tasks/onset_valid.json` and `tasks/onset_test.json`.
* t_on(0.1), min / median / max:

  | Ra | valid | test |
  |---|---|---|
  | 1e6 | 52 / 59 / 81 | 51 / 60 / 78 |
  | 1e7 | 47 / 54 / 63 | 46 / 54 / 64 |
  | 1e8 | 43 / 52 / 64 | 43 / 48 / 63 |
  | 1e9 | 42 / 47 / 61 | 42 / 49 / 61 |
  | 1e10 | 41 / 49 / 62 | 41 / 49 / 58 |
  | all | 41 / 52 / 81 | 41 / 52 / 78 |

  Every trajectory crosses. On test, t_on(0.1) lies in 41–78 for every cohort trajectory, so the rollouts from
  frame 20 all start in onset and those from 80 and 140 all start in developed flow. The rollout results by start
  frame are therefore already the per-trajectory split; only the one-step split changes.
* The 10% runs, one-step test VRMSE (physical fields), mean ± std over the two seeds, per-trajectory split
  (frame-50 split in brackets). Onset windows are 26.7% of all test windows (25.5% at frame 50):

  | Budget | Model | Onset | Developed |
  |---|---|---|---|
  | 1 h | CNextU-Net | 2.511 ± 0.653 (2.618) | 0.0783 ± 0.0022 (0.0806) |
  | 1 h | TFNO | 1.442 ± 0.292 (1.505) | 0.1203 ± 0.0001 (0.1197) |
  | 1 h | AViT | 1.244 ± 0.135 (1.299) | 0.0846 ± 0.0001 (0.0845) |
  | 4 h | CNextU-Net | 0.370 ± 0.024 (0.387) | 0.0505 ± 0.0002 (0.0498) |
  | 4 h | TFNO | 0.480 ± 0.003 (0.502) | 0.1105 ± 0.0001 (0.1090) |
  | 4 h | AViT | 0.294 ± 0.003 (0.308) | 0.0761 ± 0.0002 (0.0746) |
  | - | Persistence | 0.116 (0.121) | 0.229 (0.226) |
  | - | Released CNextU-Net | 0.733 (0.766) | 0.0382 (0.0382) |

  * Onset means drop 4–5%: the windows between frame 41 and 50 move into developed flow, and the low-Ra windows
    between 50 and 78 move into onset. Developed means change by at most 3%.
  * No ranking changes. Developed: CNextU-Net < AViT < TFNO at both budgets. Onset at 4 h: AViT < CNextU-Net <
    TFNO, all above persistence. The released CNextU-Net still leads in developed flow.
  * Scratch tables: `rbbench aggregate --tables <dir>`. `outputs/tables/` still holds the mid-project version,
    where `..._onset` meant frame 50; the next `aggregate` (with the 100% runs) rewrites it.

## 10. 100% runs and UQ training (2026-11-21/22; class account, `STAGE_DATA=1` for 100%)

### Status (pulled 2026-11-22 09:57 PST, commit 9e56e06)

Every run that started completed its budget in one allocation (`COMPLETE.json`: `training_completed`,
`budget_satisfied`; checkpoints at every milestone). Short-validation VRMSE is the 64-window monitor, not the test
score.

| Run | Job | Attempts | Train s | Data wait s | Checkpoint s | Wall h | Val 1 h / 4 h |
|---|---|---|---|---|---|---|---|
| row 2 CNextU-Net 100% s0 | 59905410_2 | 1 | 14,400 | 9 | 54 | 4.37 | 0.511 / 0.168 |
| row 3 CNextU-Net 100% s1 | 59907862_3 | 1 | 14,400 | 83 | 1,671 | 4.65 | 0.520 / 0.170 |
| row 6 TFNO 100% s0 | 59907862_6 | 2 (in-job restart) | 14,400 | 468 | 3,278 | 5.81 | 0.565 / 0.281 |
| row 7 TFNO 100% s1 | 59907862_7 | 1 | 14,400 | 21 | 4,258 | 5.46 | 0.535 / 0.274 |
| row 10 AViT 100% s0 | 59907862_10 | **failed at launch** (`0:53`, `/pub` outage), no log | | | | | |
| row 11 AViT 100% s1 | 59907862_11 | 1 | 14,400 | 3,098 | 1,279 | 5.66 | 0.486 / 0.152 |
| UQ β-NLL 10% s0–s4 (`tasks/uq.jsonl` 0–4) | 59907938_0–4 | 1 each | 3,600 | 1,399–3,582 | 17–673 | 1.60–2.03 | 0.347–0.387 |
| UQ β-NLL 100% s0–s4 (`tasks/uq.jsonl` 5–9) | 59907939_5–9 | 1 each | 3,600 | 3–4 | 449–1,071 | 1.14–1.54 | 0.341–0.373 |
| MSE 1 h 100% s0, s1 (`tasks/train_1h_f100.jsonl`) | 59907940_0–1 | 1 each | 3,600 | 3–4 | 374 | 1.11 | 0.317 / 0.325 |

* Steps in 4 h at 100%: CNextU-Net 12,142 / 12,129, TFNO 26,272 / 26,340, AViT 74,907. That is 2.8 / 6.1 / 17.5
  passes over the 274,400 training windows; the 10% runs made ~28 / ~61 / ~175 passes over theirs.
* Short validation at 4 h, 100% vs 10%: CNextU-Net 0.168–0.170 vs 0.167–0.178 (no change), TFNO 0.274–0.281 vs
  0.310–0.325, AViT 0.152 vs 0.161–0.167.
* The β-NLL ensemble members score 0.34–0.39 on short validation against 0.32–0.33 for the MSE runs on the same
  1 h schedule (mean prediction; expected cost of fitting the variance). Their calibration is evaluated by
  `eval-uq`.
* The local copy took 2.5–7.8 min per job (0.63–1.99 GB/s). With it, CNextU-Net and TFNO waited for data under
  8 min in 4 h. AViT 100% ran in 5.66 h of wall time, against 11.1–12.2 h at 10% reading `/pub` and the 14–17 h
  projected for 100% without the copy.
* Row 10 and the persistence UQ evaluation (59907864_6) failed at launch. `sacct` (owner, 2026-11-22) shows both
  started at 00:08:36 PST, on hpc3-gpu-l54-05 and -06, and ended within a second with `FAILED 0:53`: Slurm could
  not open the output file in `logs/` on `/pub`. This was 1.5 min before TFNO s0's `Errno 121`, in the same `/pub`
  outage. No log, no output, about 1 s billed. Both are to be resubmitted.

### Status (pulled 2026-11-22 16:50 PST, commit 620fd64)

Every job submitted at 10:40 PST completed. Checked from `COMPLETE.json`, `EVAL_COMPLETE_<label>.json` and the
Slurm logs: no traceback, no non-finite loss, the cohort hash 0e6dc760 and the physics audit passed in every record.

* **Row 10 (AViT 100% s0, job 59920838_10)**: complete in one attempt, 74,916 steps in 14,400 s of training.
  Local copy 3.0 min (1.61 GB/s). Wall 21,460 s (5.96 h): data waits 605 s, checkpoint saves 3,585 s (17%, the
  `/pub` write stalls again), validation 203 s. Short validation at 1 h / 4 h: 0.546 / 0.142 (s1 0.486 / 0.152).
  Peak memory 8.7 GB. Not yet evaluated.
* **Evaluations of rows 3, 6, 7, 11 (59920842)**: both checkpoints, 34,300 windows and 525 rollouts each; 10-27
  min per run. One-step test VRMSE, physical fields, all windows, 1 h / 4 h (from the logs; onset / developed split
  from `aggregate`):
  * CNextU-Net s1: 0.432 / 0.131 (s0 0.481 / 0.129);
  * TFNO s0, s1: 0.525 / 0.202 and 0.458 / 0.197;
  * AViT s1: 0.411 / 0.112.
* **Persistence UQ evaluation (59920839_6)**: valid (128.5 s) and test (624 s, noise 0-0.20) complete
  (`outputs/uq/persistence/{valid,test}/UQ_COMPLETE.json`).
* Status of every manifest row: the 12 core runs, the 6 dedicated 1 h runs at 10%, the 2 MSE 1 h runs at 100% and
  the 10 β-NLL runs all have a complete training record. Still to run: the evaluation of row 10, and the UQ
  evaluations 0-5 (seed pairs at 4 h) and 7-10 (ensembles and their MSE baselines). Those were never submitted,
  because their member runs were not all trained; now they are.

### Status (pulled 2026-11-22 19:40 PST): row 10 evaluation and the UQ evaluations

The owner submitted the row-10 evaluation (59939380_10, correlation on), the UQ seed pairs (59939381, indices 0-5)
and the ensembles with their MSE baselines (59939382, indices 7-10) at commit 620fd64.

* **Row 10 (AViT 100% s0)**: evaluation complete at 1 h and 4 h (644 s, hpc3-gpu-l54-05; 34,300 windows, 525
  rollouts, cohort hash matched, physics audit passed). One-step test VRMSE, physical fields, all windows, 1 h /
  4 h: 0.500 / 0.112 (s1 0.411 / 0.112). **All 12 core runs are now evaluated at both budgets.**
* **UQ evaluations complete** (`UQ_COMPLETE.json` on valid and test; 175 trajectories; cohort hash matched; member
  checkpoints equal to the runs' `COMPLETE.json`; no non-finite value in any `summary.parquet`). Wall time valid /
  test:
  * 0, CNextU-Net 10% seed pair at 4 h: 992 / 4,871 s;
  * 5, AViT 100% seed pair at 4 h: 324 / 1,411 s;
  * 6, persistence: 129 / 624 s (earlier, 59920839_6);
  * 7 / 8, β-NLL ensembles at 10% / 100%: 2,788 / 1,511 s and 2,795 / 1,503 s;
  * 9 / 10, MSE 1 h baselines at 10% / 100%: 955 / 592 s each. They ran side by side on hpc3-gpu-l54-04 and
    finished within 0.1 s of each other. Their outputs and checkpoints differ.
* **Not run: indices 1-4** (CNextU-Net 100%, TFNO 10% and 100%, AViT 10% seed pairs). There is no log and no
  output folder on HPC3. `sacct` (owner, 19:50 PST): all four `FAILED 0:53` at 17:43:09, elapsed 0 s, the
  launch failure seen at 00:08 (Slurm could not open the log on `/pub`). Task 5 started 3 s later and completed.
  No GPU time billed. To be resubmitted (`--array=1-4`).
* **Resubmitted as 59946048 (indices 1-4), all complete** (pulled 2026-11-23 08:30 PST; all on hpc3-gpu-l54-04,
  commit 620fd64; checks as above). Wall time valid / test:
  * 1, CNextU-Net 100% seed pair: 1,171 / 5,481 s;
  * 2, TFNO 10%: 1,217 / 3,360 s;
  * 3, TFNO 100%: 371 / 2,149 s;
  * 4, AViT 10%: 647 / 1,939 s.
* **All 11 UQ entries are complete on both splits (22 passes).** Test carries the noise levels 0-0.20 for the
  seed pairs and persistence (WP8). With this, every GPU job of the final-submission plan has run. What is left
  is Mac analysis (WP3 aggregation, WP5, WP6 matching, the WP8 and WP9 analysis, WP7) and a final `sacct` for
  the costs.

### Flow snapshots of the 100% models (job 59959731, 2026-11-23; owner)

* `visualize_cpu.sbatch` with `--fraction 1.0` on hpc3-gpu-16-03, commit 6412b3d, finished 09:07 PST.
  * Files: `outputs/visuals/rollout_*__s080__f100_4h_s0.npz` for Ra = 1e8 and 1e10 (Pr = 1, frame 80).
  * Checks: rows 2, 6 and 10 (100%, seed 0, 4 h); steps 1-30 at 512 × 128; all values finite; true frames
    identical to the 10% files. The 10% files (11-11) are untouched beside them.
  * The `seconds_per_rollout` in these files include the first call's warm-up on an unspecified GPU. They are not
    an inference benchmark; the inference times come from the profile.
* Picture at Ra = 1e8 (buoyancy, steps 1 / 12 / 30; first look, `report_figures.snapshots`):
  * At 4 h, ten times more data leaves every model's failure mode as it was.
  * CNextU-Net still tracks the plumes through step 30 and drifts locally; at 100% a cold patch appears on the
    left.
  * TFNO still blurs the plumes. Its warm bottom layer is thinner at 100%, but the interior warms by step 30.
  * AViT still shows patch-sized vertical blocks by step 12.
  * This matches the numbers: developed-flow error at 4 h moves by a few percent from 10% to 100%.
  * The figures are drawn with the results package (WP7).

### `/pub` stalls now hit checkpoint writes

The 100% runs read their data from local disk but still write checkpoints and logs to `/pub`. Every running job
lost 10–22 min at the same moments (PST, 11-22): 01:28–01:29, 02:03, 02:54 and 04:19–04:20.

* The 100% runs lost the time in checkpoint saves: single saves of 1,065–1,308 s. Checkpoint time is 54–4,258 s per
  4 h run, up to 22% of TFNO s1's wall time.
* The 10% UQ runs, which read `/pub`, lost it as data waits (523–1,409 s at the same moments).
* AViT 100% recorded most of its stall time as data waits (2,930 of 3,098 s, at the same moments). Why it is
  booked there, and not as checkpoint time, is not established.
* Possible fix, not implemented: save checkpoints to local disk and copy them to `/pub` in the background. Only the
  remaining runs and evaluations would gain.

### Incident: `/pub` I/O error during a checkpoint save (TFNO 100% s0)

* At 00:10 PST, `os.stat` on the run folder inside `atomic_torch_save` raised `OSError: [Errno 121] Remote I/O
  error`.
* `run_with_restarts.sh` restarted the run after 60 s in the same allocation. It resumed from `last_resume.pt` at
  step 4,322 (2,376 s of training) and completed.
* Repeated: ~1,530 steps, ~840 s of GPU training. Cost: ~25 min of wall time, ~17 SU. The budget counts only the
  kept training.
* This was the first real restart, and it worked as designed.

### First 100% test result: CNextU-Net seed 0 (row 2, evaluation 59907942_2)

The evaluation checks passed: 20.4 min, cohort hash matched, physics audit passed, correlation on.

One-step test VRMSE (physical fields, per-trajectory onset split, t_on(0.1)) and VRMSE after 30 rollout steps by
start frame:

| Run | Budget | All | Onset | Developed | Step 30 from 20 / 80 / 140 |
|---|---|---|---|---|---|
| 10% s0 | 1 h | 0.852 | 2.972 | 0.0798 | 4.80 / 1.45 / 1.41 |
| 10% s1 | 1 h | 0.603 | 2.049 | 0.0767 | 2.40 / 0.74 / 0.68 |
| 100% s0 | 1 h | 0.481 | 1.595 | 0.0750 | 2.58 / 0.93 / 0.83 |
| 10% s0 | 4 h | 0.131 | 0.353 | 0.0506 | 1.72 / 0.53 / 0.40 |
| 10% s1 | 4 h | 0.140 | 0.387 | 0.0504 | 1.84 / 0.53 / 0.40 |
| 100% s0 | 4 h | 0.129 | 0.351 | 0.0486 | 1.95 / 0.52 / 0.40 |
| Released (100%, ~12 h H100) | - | 0.224 | 0.733 | 0.0382 | 1.65 / 0.63 / 0.51 |

* At 4 h, ten times more data barely helps CNextU-Net: developed 0.0486 against 0.0505 (−4%), with the same
  rollouts from developed flow. In 4 h it makes only 2.8 passes over the full data, so at this budget it is limited
  by compute, not data.
* At 1 h, the 100% run is best of the three on every one-step measure. The 10% seeds differ by 1.4×, so this
  needs seed 1.
* This is one seed. The comparison waits for row 3 and the TFNO and AViT evaluations.

### Cost (estimated from the run logs; `sacct` pending)

Process wall time plus the local copy, at 40 SU per hour (1 A100 + 8 cores):

| Work | GPU-hours | SU |
|---|---|---|
| Core 100%, rows 3, 6, 7, 11 | 21.9 | ~880 |
| UQ β-NLL, 10% (5 runs) | 9.3 | ~370 |
| UQ β-NLL, 100% (5 runs) | 6.7 | ~270 |
| MSE 1 h, 100% (2 runs) | 2.3 | ~95 |
| Evaluation, row 2 | 0.3 | ~14 |
| **Total** | **40.6** | **~1,620** |

Row 2 (4.4 h, ~180 SU) was logged on 11-21. The five finished 4 h runs held 26.3 GPU-hours; with row 10 the 100%
runs come to ~32 h, at the low end of the plan's 32–38 h with the local copy (docs/final_plan.md WP2). UQ training
came to 18.3 h against the 15–18 h planned.

**Billed (`sacct`, pulled 2026-11-23 into `outputs/sacct_skose.txt`, 228 allocations).** The paid `gpu` partition
bills `billing` × elapsed. Jobs submitted from 2026-11-21 on, which is all of the final-submission work (100% runs,
UQ training, every evaluation, solver reruns and scoring), came to **2,572 SU and 64.3 GPU-hours**, against the
plan's 2,850–3,750 SU with the local copy (`docs/final_plan.md` section 6). Free CPU jobs in that period: no GPU.
Before 11-21: 2,537 SU and 63.7 GPU-hours paid, plus 18.3 GPU-hours on `free-gpu`. **Paid in all: 5,109 SU.** The
per-purpose split comes from `scripts/findings.py` (`sacct_summary.csv`).

## 11. 10% against 100% data (WP3; 2026-11-23)

All 12 core runs are evaluated at 1 h and 4 h, 24 evaluations in all (`rbbench aggregate`: 24 of 24 found, no
problems).
* Physical-field VRMSE on the test cohort. The onset split uses each trajectory's own onset frame (t_on at 10% of
  the developed kinetic energy, D29).
* Rollouts from frames 80 and 140 count as developed flow.
* The numbers come from `outputs/findings/fraction_comparison.csv` (`scripts/findings.py`) and agree with
  `outputs/tables/main_results.csv`.
* "Below 1 for 30 steps": the share of the 525 rollouts whose VRMSE stays below 1 at every step.
* "Steps ahead of persistence": the number of steps before the mean error over the developed-start rollouts first
  reaches persistence's.

4h checkpoints (mean ± std over the two seeds):

| Model | Data | One-step all | Onset | Developed | Step 30 from 20 / 80 / 140 | Below 1 for 30 steps | Steps ahead of persistence |
|---|---|---|---|---|---|---|---|
| CNextU-Net | 10% | 0.136 ± 0.006 | 0.370 ± 0.024 | 0.0505 ± 0.0002 | 1.78 / 0.53 / 0.40 | 89% | 30.0 |
| CNextU-Net | 100% | 0.130 ± 0.001 | 0.353 ± 0.003 | 0.0489 ± 0.0004 | 1.78 / 0.52 / 0.40 | 88% | 30.0 |
| TFNO | 10% | 0.209 ± 0.001 | 0.480 ± 0.002 | 0.1105 ± 0.0001 | 1.79 / 0.59 / 0.45 | 75% | 30.0 |
| TFNO | 100% | 0.199 ± 0.003 | 0.452 ± 0.014 | 0.1074 ± 0.0003 | 1.89 / 0.57 / 0.44 | 77% | 30.0 |
| AViT | 10% | 0.134 ± 0.001 | 0.294 ± 0.003 | 0.0761 ± 0.0002 | 5.42 / 0.80 / 0.65 | 63% | 24.5 |
| AViT | 100% | 0.112 ± 0.000 | 0.245 ± 0.000 | 0.0636 ± 0.0001 | 5.64 / 0.83 / 0.69 | 61% | 21.0 |
| Persistence | - | 0.199 | 0.116 | 0.2292 | 0.68 / 0.86 / 0.54 | 94% | - |
| Released CNextU-Net (100%, ~12 h H100) | - | 0.224 | 0.733 | 0.0382 | 1.65 / 0.63 / 0.51 | 77% | 30 |

1h checkpoints (mean ± std over the two seeds):

| Model | Data | One-step all | Onset | Developed | Step 30 from 20 / 80 / 140 | Below 1 for 30 steps | Steps ahead of persistence |
|---|---|---|---|---|---|---|---|
| CNextU-Net | 10% | 0.728 ± 0.176 | 2.510 ± 0.653 | 0.0783 ± 0.0022 | 3.60 / 1.09 / 1.04 | 34% | 19.5 |
| CNextU-Net | 100% | 0.456 ± 0.035 | 1.503 ± 0.131 | 0.0751 ± 0.0001 | 2.78 / 1.00 / 0.86 | 50% | 19.0 |
| TFNO | 10% | 0.473 ± 0.078 | 1.442 ± 0.292 | 0.1203 ± 0.0001 | 2.67 / 0.90 / 0.78 | 60% | 21.5 |
| TFNO | 100% | 0.491 ± 0.047 | 1.494 ± 0.183 | 0.1262 ± 0.0023 | 3.58 / 1.23 / 1.09 | 23% | 12.5 |
| AViT | 10% | 0.394 ± 0.036 | 1.244 ± 0.135 | 0.0846 ± 0.0001 | 4.67 / 1.11 / 0.98 | 34% | 12.0 |
| AViT | 100% | 0.456 ± 0.062 | 1.485 ± 0.234 | 0.0804 ± 0.0001 | 5.26 / 0.97 / 0.85 | 52% | 14.5 |
| Persistence | - | 0.199 | 0.116 | 0.2292 | 0.68 / 0.86 / 0.54 | 94% | - |
| Released CNextU-Net (100%, ~12 h H100) | - | 0.224 | 0.733 | 0.0382 | 1.65 / 0.63 / 0.51 | 77% | 30 |

Developed flow, one-step VRMSE per field, 4 h (seed mean):

| Model | Data | Buoyancy | u | w | Pressure |
|---|---|---|---|---|---|
| CNextU-Net | 10% | 0.0945 | 0.0388 | 0.0440 | 0.0247 |
| CNextU-Net | 100% | 0.0947 | 0.0371 | 0.0416 | 0.0221 |
| TFNO | 10% | 0.1743 | 0.0959 | 0.1171 | 0.0547 |
| TFNO | 100% | 0.1712 | 0.0928 | 0.1136 | 0.0520 |
| AViT | 10% | 0.1217 | 0.0614 | 0.0813 | 0.0400 |
| AViT | 100% | 0.1090 | 0.0495 | 0.0642 | 0.0315 |
| Persistence | - | 0.2778 | 0.2475 | 0.2674 | 0.1242 |
| Released CNextU-Net (100%, ~12 h H100) | - | 0.0708 | 0.0289 | 0.0327 | 0.0202 |


Change in developed one-step VRMSE:
* 10% → 100%:
  * at 1 h: CNextU-Net −4.1%, TFNO +4.9%, AViT −5.0%;
  * at 4 h: CNextU-Net −3.1%, TFNO −2.8%, AViT −16.5%.
* 1 h → 4 h:
  * at 10%: CNextU-Net −35.5%, TFNO −8.1%, AViT −10.0%;
  * at 100%: CNextU-Net −34.9%, TFNO −14.9%, AViT −21.0%.

Log spectral error at step 30 (4 h, 10% / 100%): CNextU-Net 1.317 / 1.319, TFNO 1.304 / 1.294, AViT 2.398 /
2.435. Data leaves it unchanged.

### Reading

* **At 4 h, ten times more data barely helps CNextU-Net and TFNO.** Their developed one-step error drops about 3%,
  and their rollouts do not change. AViT is the exception: −16.5%, on every field (buoyancy −10%, u −19%, w −21%,
  pressure −21%), and its onset error also drops 17%.
  * The ranking in developed flow is unchanged: CNextU-Net < AViT < TFNO.
  * AViT's gap to CNextU-Net narrows from 1.51× to 1.30×.
* **Training time matters more than data at these budgets.**
  * From 1 h to 4 h, CNextU-Net improves by 35% at both fractions.
  * With the full data, AViT and TFNO gain about twice as much from the extra hours as at 10% (−21% vs −10%, −15%
    vs −8%).
  * Passes over the training windows in 4 h: CNextU-Net 2.8 at 100% vs ~28 at 10%; TFNO 6.1 vs ~61; AViT 17.5 vs
    ~175.
  * A reading consistent with this (not tested): at 10%, AViT and TFNO have seen their subset many times and are
    limited by data, while CNextU-Net, at fewer passes, is limited by compute at both fractions.
* **The one-step gain does not reach the rollouts.** At 4 h, AViT at 100% is slightly worse over 30 steps from
  developed flow: 0.83 / 0.69 vs 0.80 / 0.65 at steps 30 from 80 / 140, 61% vs 63% below 1, and 21 vs 24.5 steps
  ahead of persistence. Training is one-step only (D28; rollout training was not taken up).
* **After 1 hour the picture is mixed.**
  * More data makes CNextU-Net stable across seeds: the all-window std falls from 0.176 to 0.035, and the share
    below 1 rises from 34% to 50%.
  * AViT's rollouts improve (52% vs 34% below 1), but its onset error rises (1.49 vs 1.24).
  * TFNO at 100% is clearly worse over rollouts after 1 h: 23% vs 60% below 1, and 12.5 vs 21.5 steps ahead of
    persistence, in both seeds.
    * Not explained. Its 1 h checkpoint follows ~1.5 passes over the full data against ~15 over the subset, with
      the learning rate still at 85% of its peak.
    * At 4 h, TFNO at 100% matches 10% on rollouts.
* **Our 100% CNextU-Net against the released one.**
  * The released model's one-step error in developed flow is 22% lower (0.0382 vs 0.0489; ours is 1.28×).
  * Ours is better at onset (0.353 vs 0.733) and more stable over rollouts (0.52 / 0.40 vs 0.63 / 0.51 at step 30;
    88% vs 77% below 1).
  * Ten times more data took our gap from 1.32× to 1.28×. The rest is training length: the released model
    trained ~12 h on an H100, while ours made 2.8 passes in 4 h on an A100.
* **Buoyancy stays the hardest field** in developed flow for every model. CNextU-Net's buoyancy error does not move
  with data (0.0945 → 0.0947); its velocity and pressure errors improve 4–11%.
* **From frame 20 (onset), persistence still wins every rollout** (0.68 at step 30 against ≥ 1.65).
* **Cost:** the six 100% runs held 33.4 GPU-hours (1,338 SU) against 49.8 (1,907 SU) for the six 10% runs, thanks
  to the node-local copy (D29). The data did not cost more GPU time; the 10% runs waited on `/pub`.
* **Caveats:** two seeds per configuration; one 10% subset draw shared by the seeds; one-step training only; fp32
  for all.

### Fix found while aggregating: figures pooled 10% and 100% runs

* `findings_figures.evaluated_runs` did not filter by data fraction, and `_load` treats every run of a model as a
  seed. With the 100% runs evaluated, the evaluation figures of `scripts/findings.py` averaged both fractions into
  one "seed mean" labelled "10% data". So would `scripts/report_figures.py` on its next run.
* The pooled figures existed only in `outputs/findings/` for about an hour. No table or number was affected: the
  tables group by fraction. `reports/figures/` was not regenerated.
* Fix:
  * `evaluated_runs(..., fraction=)` filters by fraction.
  * `findings.py` draws every evaluation and solver figure per fraction (`_f010`, `_f100`), with the label taken
    from the runs it was given.
  * `report_figures.py` draws from the 10% runs only (`fraction=0.1` by default), so a rerun reproduces the
    mid-project figures. Checked on the five evaluation figures.
  * The pilot-vs-actual figure is 10% only, since the pilots predicted those runs.
  * `sacct` purposes now split "10% runs", "100% runs", "dedicated 1 h runs" and "UQ ensemble training"; the run
    table now includes the UQ and dedicated 1 h manifests.
  * Tests: `tests/test_findings_fractions.py`.

### Still to do for the report (WP7)

Done 2026-11-23 (section 15): `scripts/final_figures.py` draws the report figures with both fractions and the
per-trajectory onset split into `reports/figures/final/`; the mid-project figures keep frame 50; the "which model
when" table is updated with the 100% results.

## 12. Heat transport per Rayleigh number (WP5; D28; 2026-11-23)

**What is compared** (the professors' request, D28):
* Per rollout from developed flow (frames 80 and 140; 350 rollouts, 70 per Ra: 7 Pr × 5 trajectories × 2
  starts), the volume Nusselt number Nu = 1 + ⟨w b⟩/κ is averaged over the 30 steps, predicted and true alike.
* Per Rayleigh number: the median over rollouts of the predicted and true averages, and of the relative error
  (pred − true) / true, signed and absolute. Then the mean over the two seeds.
* `scripts/findings.py` writes `outputs/findings/nusselt_rollouts.csv` (per rollout), `nusselt_by_rayleigh.csv`
  and the figure `nusselt_by_rayleigh_{1h,4h}_test` (Nu, bias and |error| per Ra; 10% open and 100% filled).
* Tests: `tests/test_findings_nusselt.py`.
* The all-Ra values at 10% reproduce the mid-project table (`tab:nusselt`) exactly.

Median true rollout-averaged Nu: Ra 1e+06: 7.9, Ra 1e+07: 13.3, Ra 1e+08: 23.2, Ra 1e+09: 44.1, Ra 1e+10: 96.1.

4 h checkpoints, median signed relative error per Ra, and over all Ra (signed / |error|):

| Model | Ra 1e+06 | Ra 1e+07 | Ra 1e+08 | Ra 1e+09 | Ra 1e+10 | All Ra: signed / abs |
|---|---|---|---|---|---|---|
| CNextU-Net 10% | -3% | -3% | -9% | -15% | +35% | -1% / 49% |
| CNextU-Net 100% | -8% | +6% | -5% | +9% | +41% | +2% / 49% |
| TFNO 10% | -2% | +16% | +19% | -3% | -14% | +6% / 20% |
| TFNO 100% | -3% | +15% | +17% | +5% | -13% | +8% / 21% |
| AViT 10% | -11% | -8% | -13% | -18% | -43% | -17% / 27% |
| AViT 100% | -5% | -17% | -19% | -14% | -38% | -17% / 25% |
| Persistence | -2% | -3% | +6% | +7% | +6% | +2% / 27% |
| Released CNextU-Net | +34% | +73% | +121% | +165% | +299% | +108% / 114% |

1 h checkpoints, over all Ra (signed / |error|):

| Model | 10% | 100% |
|---|---|---|
| CNextU-Net | +545% / 548% | +133% / 153% |
| TFNO | +20% / 91% | +29% / 48% |
| AViT | +14% / 35% | -28% / 44% |

### Reading

* **TFNO comes closest at 4 h** (median |error| 20–21%), with a small bias at every Ra: +15–19% at Ra 1e7–1e8 and
  −13% at 1e10. Below Ra 1e10 it beats persistence's 17–32%. The mid-project finding holds at 100%.
* **AViT carries too little heat at every Ra**, increasingly so at high Ra (−38 to −43% at 1e10). More data does
  not change it (−17% overall at both fractions).
* **Our CNextU-Net is nearly unbiased up to Ra 1e9 but scattered.** Its median |error| grows from 19–21% at Ra 1e6
  to ~100% at 1e10, with errors on both sides; at Ra 1e10 it overshoots by 35–41%.
* **Ten times more data barely moves heat transport at 4 h** for any model (all-Ra |error| 49 → 49%, 20 → 21%,
  27 → 25%). This is the same pattern as the one-step and rollout errors (section 11).
* **After 1 hour, CNextU-Net carries far too much heat**: +545% at 10% and +133% at 100%. More data reduces it
  4×, but it stays the worst. TFNO and AViT are within about ±30% in the median.
* **The released CNextU-Net carries twice the true heat** over a rollout: +108% overall, from +34% at Ra 1e6 to
  +299% at 1e10.
  * It is right at first and then drifts. Median signed error of the instantaneous Nu by step (all Ra): −4%
    (step 1), −1% (3), +22% (6), +100% (12), +169% (20), +201% (30). At Ra 1e10 it reaches +731% at step 30.
  * Ours at 100% / 4 h / seed 0 drift less over 30 steps: CNextU-Net −1% → −17%, TFNO −4% → +27%, AViT −1% → −26%.
  * The released model has the best one-step error in developed flow (0.0382), so **a low one-step error does not
    guarantee the right heat flux over a rollout**. This fits its less stable rollouts (77% vs our 88% below
    VRMSE 1).
  * A possible cause, not tested: Nu weights ⟨w b⟩ by 1/κ = √(Ra Pr), up to 3 × 10⁵, so small-scale w–b
    correlations that grow over a rollout are amplified most at high Ra.
* **Persistence's error (17–34%) is the natural variability**: how far one snapshot's Nu lies from the 30-step
  mean. A model must beat it to add information about heat transport.
  * TFNO at 4 h does so below Ra 1e10 (9–29% against 17–32%).
  * AViT roughly matches it up to Ra 1e9 (clearly better only at 1e7: 20–22% against 26%) and falls behind at
    1e10.
  * CNextU-Net never beats it (19–21% against 17% even at Ra 1e6).
* **Heat transport ranks the models differently from VRMSE.** CNextU-Net has the lowest VRMSE; TFNO the closest
  heat transport; AViT is biased low.

### Caveats

* **The true average is not a converged Nu(Ra).**
  * Over 30 steps (7.5 time units), the true heat flux through the bottom wall exceeds the volume average, which
    exceeds the top wall's. Medians at Ra 1e10: 141 / 96 / 61. The gap between wall and volume is 13–37% (larger
    at high Ra).
  * So the flow is not statistically stationary over a window. Predicted and true use the same volume definition,
    so the comparison is fair, but the values are not meant for comparison with Nu–Ra scaling laws.
  * The median true values grow roughly as Ra^0.27 (7.9 → 96.1 over four decades).
* **The instantaneous Nu swings widely** (true values down to −339 at Ra 1e10), and one Ra 1e10 rollout has a
  negative true average (−24). Hence medians, not means; the aggregate table's `nusselt_rel_err` (a mean per
  step) is dominated by such values and is not used.
* **Seeds:** two per configuration. The released checkpoint and persistence are single.

## 13. Numerical-solver baseline: grid matching (WP6; D25, D28, D29; 2026-11-23)

**What is compared.**
* Per regime (Ra 1e6, 1e8 and 1e10 at Pr 1), the same 10 rollouts: 5 test trajectories × starts 80 and 140.
* Sources:
  * the six Dedalus grids, restarted from the last input frame (one CPU core per rollout, including setup);
  * our models at 4 h, seed mean, on one A100 at batch 1;
  * the released CNextU-Net and persistence.
* Rule (fixed before the solver ran, D29): the coarsest grid whose mean VRMSE is at or below our 100% / 4 h
  CNextU-Net's at steps 1, 10 and 30. A divergence counts as a failure.
* Cost per rollout in SU equivalents: 1 per core-hour, 32 per GPU-hour. Training is the billed SU of the 100%
  runs: 178 and 191, mean 185.
* Outputs from `scripts/findings.py`: `outputs/findings/solver_comparison.csv`, `solver_matching.csv` and
  `solver_matching_4h_test`. Tests: `tests/test_findings_solver.py`.
* The two older solver figures (`solver_vs_models_rollout_*`, `solver_cost_accuracy_*`), built for the 35-regime
  design, are replaced.

| Regime | CNextU-Net 100% / 4 h at steps 1 / 10 / 30 | Matching grid | Solver at steps 1 / 10 / 30 | Seconds per rollout: solver (1 core) / model (A100) | SU-eq per rollout: solver / model | Break-even rollouts (with training) |
|---|---|---|---|---|---|---|
| Ra 1e6 | 0.011 / 0.112 / 0.355 | **128 × 32** | 0.0008 / 0.0010 / 0.0011 | 15.7 / 0.25 | 0.0044 / 0.0022 | ~86,000 |
| Ra 1e8 | 0.029 / 0.172 / 0.378 | **256 × 64** | 0.008 / 0.136 / 0.251 | 115 / 0.25 | 0.032 / 0.0022 | ~6,200 |
| Ra 1e10 | 0.099 / 0.329 / 0.618 | **none** | (see the time-step finding below) | 512 × 128: 1,278 | | |

Against our 10% / 4 h CNextU-Net, the Ra 1e8 match is 192 × 48 (62 s; break-even ~12,900); Ra 1e6 and 1e10 do not
change. Against the released CNextU-Net: 128 × 32, 192 × 48 and none.

### Reading

* **At Ra 1e6 the solver wins outright.**
  * From 128 × 32 up, it is more than 100× more accurate than CNextU-Net at steps 10 and 30: VRMSE ~0.001
    against 0.11 and 0.36; 110× and 320× on 128 × 32, over 1,000× on the finer grids at step 30.
  * Even 64 × 16 reaches 0.045 at step 30. It fails the rule only at step 1 (0.014 against 0.011): the error of
    resampling the initial state to that grid.
  * A rollout costs 16 s on one core against 0.25 s on an A100: about twice the model in SU equivalents.
  * With its 185 SU of training, the model needs ~86,000 rollouts to break even, and it never reaches the
    solver's accuracy here.
  * The models' error at Ra 1e6 is therefore pure model error, not chaos: the flow is predictable to 1e-3 over 30
    steps.
* **At Ra 1e8, 256 × 64 matches.**
  * It takes 115 s per rollout: 465× the model's wall time and 15× its SU equivalent.
  * 192 × 48 misses by 3% at step 10 (0.177 against 0.172).
  * Break-even with training: ~6,200 rollouts.
* **At Ra 1e10, no grid matches** at steps 10 and 30: the solver has 0.37–0.64 at step 10 against CNextU-Net's
  0.33. 64 × 16 diverges in 3 of 10 rollouts. This result is affected by the time step (next subsection).
* **More data hardly moves the match:** only Ra 1e8 changes, from 192 × 48 against the 10% model to 256 × 64
  against the 100% model.
* **Wall time and SU tell different stories.** On wall time the model is 60–5,000× faster. In SU, a core-hour
  costs 1 and a GPU-hour 32, so the solver at its matching grid costs 2–15× the model per rollout before training
  is counted.
* **Data generation is not counted.** The training set itself came from this solver: 6,000–50,000 s per
  simulation in The Well, ~60 h on 12 × 64 cores.

### Finding: our solver's time step is up to 128× larger than the data's (2026-11-23)

* The data were generated by `RudyMorel/the-well-rbc-sf` (dataset card at `e63dec8`), not by the Dedalus example
  that D25 copied.
  * `src/generate_rbc.py`: the same equations, bases, 3/2 dealiasing, RK222, maximum step 0.125, float64,
    512 × 128.
  * But `CFL(safety=0.5/4/safety_factor)` with `safety_factor = 32` for `rbc2d` (`scripts/generate.py`), i.e.
    **0.0039**, and `min_dt = 1e-8`.
  * Ours uses the example's **0.5**, so whenever the CFL limit binds, our steps are up to 128× larger.
  * The card's "single precision" does not match the generator's `dtype = np.float64`; the stored frames are
    float32.
* **Effect.**
  * At Ra 1e6 and 1e8 the restart at 512 × 128 reproduces the data at step 1 to 2e-4 and 7e-4, so no effect is
    visible there.
  * At Ra 1e10 the 512 × 128 restart has VRMSE 0.167 at step 1 (buoyancy 0.30), larger than 384 × 96's 0.071, and
    it varies a lot between rollouts (0.02–0.37).
  * Its spectrum piles up energy at the grid scale: at k_x 120–255 it is 9× the true energy after one step and
    26× after 10. Coarser grids pile up at their own smallest scales (11–22× at step 10).
  * A pile-up at the resolution limit is the signature of a spectral run with too large a step or too coarse a
    grid. Our time step is the main suspect; this is not tested.
  * At Ra 1e8, the 512 × 128 error rises from 7e-4 to 0.05 within 4 steps; how much of that is the step and how
    much chaos is not known.
* **Consequences.**
  * D25's premise ("at 512 × 128 the restart is the dataset's own reproducibility limit") does not hold at
    Ra 1e10 with our time step.
  * The Ra 1e10 "no match" may come from the step, not the grid.
  * The Ra 1e6 and 1e8 matches stand. The solver is already more accurate there, and a smaller step would only
    make it more accurate and more expensive.
  * With the data's own step, a 512 × 128 rollout at Ra 1e10 would cost up to ~128 × 1,278 s ≈ 45 h on one core.
    This is consistent with The Well's 6,000–50,000 s per simulation on 8 processes.
* **Options (owner).** Solver jobs on the class partition cost 40 SU per hour per 8-core job (D31). Rough
  estimates:
  * (a) Report as is, with the time step stated as a limitation. No cost.
  * (b) Diagnostic: 8 Ra 1e10 rollouts at 512 × 128 for the first 3 output steps, at the data's safety (0.0039)
    and at 0.05. This tests whether the pile-up and the step-1 error disappear. About 5 h in one job, ~200 SU.
  * (c) Rerun Ra 1e8 and 1e10 on all grids at safety 0.05 (10× smaller steps): ~87 core-hours, ~450 SU. At the
    data's 0.0039 the 512 × 128 rollouts alone take ~45 h each, which is not feasible in the time left.
* **Decision (owner, 2026-11-23): (a).** Nothing is rerun.
  * The report gives the Ra 1e6 and 1e8 matches.
  * Ra 1e10 is reported as "no grid matches CNextU-Net with our solver's time step". The limitation is stated:
    our CFL safety is 0.5 against the data's 0.0039, and at Ra 1e10 the restart piles up small-scale energy.
  * The 512 × 128 restart is not called the dataset's reproducibility limit at Ra 1e10.

## 14. Uncertainty (WP9, D30) and input-noise robustness (WP8, D17) (2026-11-23)

**What is analysed.** All 11 `eval-uq` ensembles on validation (calibration) and test, from `outputs/uq/`:
* the six 4 h seed pairs (3 models × 10% / 100%);
* persistence;
* the two 5-member β-NLL CNextU-Net ensembles at 1 h (10%, 100%);
* their two 1 h MSE pairs.

`scripts/uq_findings.py` (called by `scripts/findings.py`) writes `outputs/findings/uq/`:
* tables: `uq_summary.csv`, `uq_conformal.csv`, `uq_shifts.csv`, `uq_rank_pit.csv`, `noise_robustness.csv`,
  `uq_yprofile.csv`;
* figures: `uq_calibration`, `uq_variance_parts`, `uq_rank_pit`, `uq_conformal_width`, `noise_robustness`.

Statistics are in `rbbench.uq_analysis`, tested on synthetic data with known answers (`tests/test_uq_analysis.py`).

Conventions:
* Normalised units, field mean.
* One step: every 4th window of every test trajectory, split by the per-trajectory onset (D29).
* Rollouts from developed flow (frames 80 and 140).
* Conformal: split from validation to test, per field, with one q-hat per rollout step, at 128 random grid points
  per window (32 under noise).
* Spread-skill: corrected for the finite ensemble, so a consistent ensemble scores 1.

### UQ-A: the β-NLL deep ensembles (CNextU-Net, 1 h, 5 members)

| | One step, developed | Rollout step 10 | Rollout step 30 |
|---|---|---|---|
| Ensemble-mean VRMSE, 10% / 100% (MSE pair: 0.0773 / 0.0773 at one step) | 0.0792 / 0.0775 | 0.271 / 0.263 | 0.505 / 0.493 |
| CRPS against the MSE model's MAE (100%) | 0.034 vs 0.047 (−28%) | 0.133 vs 0.182 (−27%) | 0.262 vs 0.388 (−32%) |
| Gaussian coverage, 50% / 90% (100%) | 0.71 / 0.95 (all windows 0.76 / 0.96) | 0.39 / 0.73 | 0.42 / 0.76 |
| Spread-skill ratio (100%) | 1.13 | 0.69 | 0.90 |
| Aleatoric share of the predicted variance | 91% | 11% | 2% |

* **The ensemble mean is as accurate as two MSE runs averaged,** and the forecast distribution adds information:
  CRPS is 26–32% below the absolute error of an MSE point forecast at every horizon. The variance output costs
  no accuracy here.
* **At one step the intervals are slightly too wide:** 96% of points fall in the 90% interval, the PIT histogram
  is hump-shaped (4% in the 5% tails against 10%), and the spread-skill ratio is 1.13. At onset they are much
  too wide (90% inside the 50% interval).
* **Along a rollout they become too narrow:** 90% coverage falls to 73% by step 10, the PIT is U-shaped (30% in
  the tails), and the spread-skill ratio drops to 0.69.
  * The aleatoric variance falls along the rollout (0.0087 → 0.0034 → 0.0030). The model is confident on its own
    smoother inputs.
  * The epistemic variance (the members' divergence) grows 30-fold by step 10 and dominates from step ~4.
  * The one-step variance is not propagated by sampling: the limitation stated in D30, now measured.
* **More data does not shrink the uncertainty after 1 h.** The 10% and 100% ensembles agree to 1–3% on every
  measure: epistemic variance 0.0008 at one step for both, aleatoric 0.0079 for both.
  * The lecture's expectation (epistemic variance shrinks with data) is not visible at this budget.
  * At 1 h a CNextU-Net sees under one pass of the full data, so it is limited by compute, as in section 11.
* **Boundary layers** (buoyancy, one step, developed, 100%):
  * The error peaks a few rows above the bottom wall (RMSE 0.194 at row 4), and the predicted std peaks there too
    but falls 16% short.
  * In the interior the std is 4–16% too large.
  * On the wall rows themselves it is about 2× too large (0.11 against 0.04–0.05): the model does not learn that
    the walls' values are fixed.

### UQ-B: seed pairs, conformal intervals and shifts (all three families)

**Seed pairs are under-dispersed where it matters.**
* One-step spread-skill ratios (10% / 100%): CNextU-Net 0.49 / 0.41, TFNO 0.53 / 0.50, AViT 0.70 / 0.44. They
  rise to 0.84–0.89 by rollout step 30 as the two seeds' rollouts diverge.
* Their rank histograms are nearly flat (0.31–0.36 per rank at one step). This is because a rank histogram
  counts every grid point equally, while the spread-skill ratio is dominated by the large errors. Flat rank
  histograms do not imply calibration (Hamill 2001).
* **More data makes the seeds agree more:** one-step epistemic variance falls 71% for AViT (0.0013 → 0.0004),
  35% for CNextU-Net and 15% for TFNO. This is the data effect the β-NLL ensembles do not show at 1 h.

**Split-conformal 90% intervals hold their coverage on test** (0.899–0.904 for every model and scale), so the
validation and test splits behave as exchangeable.
* Coverage is marginal only: one q-hat for all windows over-covers onset (0.94–0.99) and under-covers developed
  flow (0.87–0.88).
* Width of the 90% interval (constant scale):

| Model (4 h) | One step, 10% / 100% | Rollout step 30, 10% / 100% |
|---|---|---|
| CNextU-Net | 0.116 / 0.112 | 1.74 / 1.71 |
| TFNO | 0.293 / 0.284 | 1.73 / 1.67 |
| AViT | 0.185 / 0.153 | 2.39 / 2.49 |
| Persistence | 0.654 | 2.49 |
| CNextU-Net β-NLL 1 h, Gaussian scale | 0.140 / 0.136 | 1.64 / 1.61 |
| CNextU-Net MSE 1 h | 0.199 / 0.197 | 1.95 / 1.99 |

* The widths rank the models as their errors do; by step 30 TFNO's intervals are as narrow as CNextU-Net's.
* The β-NLL scale gives intervals 30% narrower than its MSE counterpart at one step, with the same coverage.
* Scaling by the two seeds' spread widens the intervals on average (0.17 against 0.11 for CNextU-Net) but
  improves the coverage within each phase a little (onset 0.94, developed 0.88).

**Shifts** (90% nominal):
* **Longer rollouts** (the q-hat of step 1 kept): a constant-width interval collapses.
  * Coverage at steps 10 / 30: CNextU-Net 0.57 / 0.31, TFNO 0.62 / 0.43, AViT 0.32 / 0.24, persistence 0.61 /
    0.59, and the β-NLL Gaussian scale 0.62 / 0.66.
  * An interval scaled by the members' spread stays valid: seed pairs 0.87–0.91 and the five β-NLL means
    0.92–0.94 at every step.
  * So the ensembles' disagreement tracks how the rollout error grows; the aleatoric head does not.
* **Noisy inputs** (clean q-hat, one step): coverage at σ = 0.05 / 0.20:
  * CNextU-Net 0.90 / 0.76–0.78, TFNO 0.89 / 0.70–0.73, persistence 0.90 / 0.75;
  * AViT 0.78–0.87 / 0.42–0.56, worst at 100%;
  * the spread scale keeps AViT at 0.81–0.86.
  * At rollout step 10, noise barely matters (≥ 0.88 except AViT's constant scale, 0.82–0.85 at σ = 0.2).
* **Rayleigh number** (one step, Ra = 1e10 test windows):
  * Calibrated on Ra ≤ 1e9: coverage 0.66 for CNextU-Net (100%), 0.70 AViT, 0.76 TFNO, 0.83 persistence. The
    β-NLL Gaussian scale reaches 0.85, its predicted std capturing part of the regime's difficulty.
  * Even calibrating on all validation gives only 0.76 on Ra 1e10 for CNextU-Net.
  * Recalibrating on just two Ra = 1e10 validation trajectories restores 0.84–0.87 (constant), 0.90 (spread) and
    0.90 (β-NLL).

### Input-noise robustness (WP8)

Gaussian noise of σ (normalised units; walls not perturbed, D17) on the four input frames; the same draws for
every model. VRMSE relative to clean, one step in developed flow:

| Model (4 h) | σ = 0.01 | 0.05 | 0.10 | 0.20 | Clean → σ = 0.2 VRMSE |
|---|---|---|---|---|---|
| CNextU-Net 10% / 100% | 1.00 / 1.00 | 1.04 / 1.04 | 1.14 / 1.15 | 1.46 / 1.47 | 0.049 → 0.072 (100%) |
| TFNO 10% / 100% | 1.01 / 1.01 | 1.09 / 1.10 | 1.25 / 1.27 | 1.57 / 1.62 | 0.108 → 0.175 |
| AViT 10% / 100% | 1.02 / 1.07 | 1.33 / 1.88 | 1.89 / 2.87 | 2.94 / 4.27 | 0.064 → 0.272 |
| Persistence | 1.00 | 1.07 | 1.20 | 1.56 | 0.230 → 0.359 |

* **CNextU-Net is the most robust and stays the most accurate at every noise level.** TFNO degrades about like
  persistence.
* **AViT is the most fragile, and more data makes it more so.**
  * The 100% model is better clean (0.064 against 0.076) but worse from σ = 0.05 (0.120 against 0.101).
  * At σ ≥ 0.05 it falls behind TFNO.
  * A reading consistent with this (not tested): the patch embedding maps noise within a patch to tokens it never
    saw in training, and more training tightens its fit to clean inputs.
* **Over a rollout, input noise fades.** At step 10 the VRMSE rises at most 13% at σ = 0.2 for CNextU-Net, TFNO
  and persistence (AViT 39–53%), and at step 30 at most 14%: the rollout's own error dominates.
* Over all windows the ratios are much larger (up to 64× for AViT, 39× for persistence at σ = 0.2): in the nearly
  still onset windows the true field barely varies, so any noise is large relative to it. The developed-flow
  numbers are the meaningful ones.

## 15. Results package for the final report (WP7; 2026-11-23)

Every GPU job of `docs/final_plan.md` has run; this section indexes the results the final report is written from.
Rebuild everything from the pulled outputs on the Mac (no data, no GPU):

```
.venv/bin/rbbench aggregate ...            # outputs/tables/ (section 11 lists the command's inputs)
.venv/bin/python scripts/findings.py       # outputs/findings/ (+ uq/), tables and exploratory figures
.venv/bin/python scripts/final_figures.py  # reports/figures/final/fig_*.pdf, at printed size
```

`reports/sync_figures.sh` runs the last two plus the mid-project figures (`scripts/report_figures.py`, unchanged:
10% only, frame-50 split).

### Final-report figures (`reports/figures/final/`)

Conventions in every figure: colour = model; solid line / filled marker = 100% data, dashed / open = 10%;
persistence dotted; the released CNextU-Net dashed black (its study evaluation, same cohort and rollouts).
Developed one-step windows start at or after their trajectory's own onset frame (D29, `tasks/onset_test.json`); the
figure helpers reproduce `fraction_comparison.csv` exactly (checked for all 24 evaluations and the released model).

| Figure | Message | Source |
|---|---|---|
| `fig_data_scaling` | 10% → 100% at 1 h and 4 h: one step developed, onset, and 30 steps from developed flow. Only AViT gains clearly at 4 h; rollouts do not improve | `fraction_comparison.csv` (section 11) |
| `fig_accuracy_cost` | developed error against active training time, allocated GPU-hours per run and inference time, both fractions | `fraction_comparison.csv`, `runs.csv`, `resource_use.csv` |
| `fig_test_by_window` | one-step error by window start, 10% and 100% panels; onset zone shaded up to the earliest t_on (41), lighter to the latest (78) | evaluations |
| `fig_rollouts` | rollout error from frames 80/140 and Kaplan–Meier survival below VRMSE 1, at 1 h and 4 h; shows TFNO 100%'s unstable 1 h rollouts | evaluations |
| `fig_by_rayleigh` | by Ra (4 h): developed one step, step 30, signed Nusselt error of the rollout-averaged Nu (released +34% to +299%, off scale above 1e8) | evaluations, `nusselt_by_rayleigh.csv` (section 12) |
| `fig_spectra` | spectra at 100% / 4 h (10% version: mid-project `fig_spectra`; unchanged with data, section 11) | evaluations |
| `fig_solver` | Dedalus grids against CNextU-Net 100% / 4 h per Ra, and each grid's worst ratio over steps 1/10/30 against its cost | `solver_comparison.csv`, `solver_matching.csv` (section 13) |
| `fig_uq` | β-NLL ensemble coverage along the rollout; conformal 90% kept from step 1 (spread-scaled vs constant); spread-skill ratio | `uq/uq_summary.csv`, `uq/uq_shifts.csv` (section 14) |
| `fig_noise` | VRMSE against input noise σ, one step and rollout step 10 | `uq/noise_robustness.csv` (section 14) |
| `fig_time` | GPU time held per 4-h run, 12 runs: training, data waits, other | `runs.csv` |
| `fig_training_f010`, `fig_training_f100` | training loss and validation VRMSE against active training time | run metrics |
| `fig_snapshots_fractions_buoyancy_step30_<rollout>` | true buoyancy at step 30 above each model at 10% (left) and 100% (right); Ra 1e8 and 1e10 | `outputs/visuals/` |
| `fig_snapshots_buoyancy_<rollout>__f{010,100}_4h_s0` | true flow and each model at steps 1, 12, 30, per fraction | `outputs/visuals/` |
| `fig_onset_aligned` | one-step error against window start − t_on (4 h, both fractions, released, persistence); CNextU-Net 100% per Ra from frame 0 and from t_on | evaluations, `tasks/onset_test.json` (section 16) |
| `fig_nusselt` | predicted against true rollout-averaged Nu per Ra at 1 h and 4 h, medians with the middle 50% of rollouts; truth as a band | `nusselt_by_rayleigh.csv` (sections 12, 16) |
| `fig_uq_reliability` | RMSE in deciles of the predicted std (one step, rollout step 10); conformal 90% coverage per Ra, constant against spread-scaled | `uq/uq_reliability.csv`, `uq/uq_coverage_by_rayleigh.csv` (section 16) |

Accuracy tables (one step all / onset / developed, rollouts, field-wise, both checkpoints, both fractions, released
and persistence) are in section 11; Nusselt per Ra in section 12; the solver in section 13; uncertainty and noise
in section 14. Not drawn as final figures: the paper-protocol tables (`outputs/tables/paper_protocol.csv`) and the
three failure thresholds (`main_results.csv`, `survival_thr{1,2,5}`, `km_median_failure_step_thr{1,2,5}`).

### Cost per 4-h run, both fractions (`runs.csv`, `resource_use.csv`; A100 80 GB, batch 64, fp32)

| Model | Data | Active training | GPU time held (range) | Waiting for data | Other | SU (2 runs, logs) | Passes over the data | GPU busy |
|---|---|---|---|---|---|---|---|---|
| CNextU-Net | 10% | 4.0 h | 5.6 h (5.2–6.0) | 0.97 h | 0.64 h | 380 | 28 | 72% |
| CNextU-Net | 100% | 4.0 h | 4.5 h (4.4–4.6) | 0.01 h | 0.49 h | 361 | 2 | 89% |
| TFNO | 10% | 4.0 h | 7.0 h (6.9–7.1) | 2.68 h | 0.32 h | 560 | 61 | 57% |
| TFNO | 100% | 4.0 h | 5.6 h (5.5–5.8) | 0.07 h | 1.57 h | 451 | 6 | 71% |
| AViT | 10% | 4.0 h | 11.6 h (11.1–12.2) | 6.69 h | 0.94 h | 931 | 175 | 34% |
| AViT | 100% | 4.0 h | 5.8 h (5.7–6.0) | 0.51 h | 1.31 h | 466 | 17 | 69% |

* The 100% runs held less GPU time than the 10% runs, although they read ten times more data: they read from the
  node-local copy (D29), the 10% runs from `/pub`. Their "other" time is the copy (4–8 min), the in-job restart of
  TFNO s0, and checkpoint writes during `/pub` write stalls (up to 22% of wall time; section 10).
* All six 10% runs: 24.0 h active, 48.5 h held; all six 100% runs: 24.0 h active, 31.9 h held.
* "Passes over the data" are the logged epochs (training windows seen / windows in the subset).

| Model | Parameters | Training memory (allocated / reserved) | Inference per frame (batch 1) | 30-step rollout | Inference memory |
|---|---|---|---|---|---|
| CNextU-Net | 18.58 M | 60.8 / 64.8 GB | 8.3 ms | 248 ms | 0.31 GB |
| TFNO | 19.28 M | 48.7 / 57.1 GB | 4.4 ms | 133–135 ms | 0.44 GB |
| AViT | 18.57 M | 8.7 / 8.9 GB | 5.4–5.5 ms | 163–168 ms | 0.23 GB |

Inference is the same at both fractions (same architecture); batched, AViT is cheapest per sample (0.89 / 3.15 /
6.74 ms at batch 64 for AViT / TFNO / CNextU-Net, section 3).

### Compute billed for the whole project (final `sacct`, pulled 2026-11-23 after the last job; `outputs/findings/sacct_summary.csv`)

| Purpose | Partition | Jobs | GPU-hours | SU |
|---|---|---|---|---|
| 10% runs | gpu | 9 | 47.7 | 1,907 |
| 100% runs | gpu | 12 | 33.4 | 1,337 |
| UQ ensemble training (β-NLL, 10 runs) | gpu | 10 | 16.1 | 644 |
| UQ and noise evaluation | gpu | 16 | 10.6 | 425 |
| Dedicated 1 h runs (10% MSE; 100% MSE pair for UQ) | gpu | 8 | 10.1 | 403 |
| Test evaluations (core runs at 1 h and 4 h, persistence, released, dedicated 1 h runs) | gpu | 20 | 7.6 | 303 |
| Pipeline check | gpu | 1 | 2.3 | 84 |
| Numerical solver (rerun of 2 grids, scoring) | gpu | 3 | 0.1 | 5 |
| Flow snapshots of the 100% models | gpu | 1 | 0.06 | 3 |
| Free partitions (before D31: 10% first attempts, learning-rate search, pipeline check, profiling, replication try, 75 solver tasks, data, setup, 10% snapshots) | free, free-gpu | 148 | 18.3 | 0 |
| **All** | | | **146.4** (128.0 paid) | **5,111** |

* This is the final accounting: no job ran after this `sacct` (the last, 59959731, flow snapshots of the 100%
  models, 3 min 53 s). The class account's balance was not queried.
* Core study (12 runs of 4 h): 81.1 GPU-hours held on the paid partition plus 2.2 on free-gpu, against the
  abstract's ~100 GPU-h and the revised ~131–142; the node-local copy saved the difference.

### Which model under which constraint (updated with the 100% runs; 4 h unless stated)

| If the priority is | Best of the three | Trade-off and evidence |
|---|---|---|
| Accurate, stable forecasts of developed convection | CNextU-Net, at both fractions | Developed one step 0.0505 (10%) / 0.0489 (100%); 88–89% of rollouts stay below VRMSE 1; slowest inference (248 ms per 30 steps), 61 GB training memory. 1.28× the released model's one-step error, but more stable over rollouts (step 30 from 80/140: 0.52 / 0.40 vs 0.63 / 0.51) |
| Fastest single forecast (batch 1) | TFNO (133–135 ms per 30 steps) | Largest one-step error (0.107–0.111 developed); too smooth: loses energy at k_x ≈ 25–240 after one step, from k_x ≈ 10 by step 30; gains ~3% from data; after 1 h at 100% its rollouts are unstable (23% below 1, both seeds) |
| Least training memory; cheapest batched forecasts | AViT (8.7 GB; 0.89 ms per sample at batch 64) | Gains most from data (−16.5% developed, 0.0761 → 0.0636), but its rollouts do not (61% below 1; behind persistence after ~21 steps); patch-block artifacts; most fragile to input noise (×4.3 at σ = 0.2 at 100%, worse than at 10% from σ = 0.05) |
| More training data, same 4 h budget | AViT benefits; CNextU-Net, TFNO barely | 10% → 100%: AViT −16.5%, CNextU-Net −3.1%, TFNO −2.8% (developed one step); no model's rollouts improve. 1 h → 4 h matters more for CNextU-Net (−35%) |
| Only one hour of training | 10%: AViT (one step), TFNO (rollouts). 100%: CNextU-Net or AViT | 100% / 1 h: all-window one step CNextU-Net 0.456, AViT 0.456, TFNO 0.491; developed 0.0751 / 0.0804 / 0.126; below 1 for 30 steps 50% / 52% / 23% |
| Convection onset (before t_on) | None: persistence | Onset one step: persistence 0.116 against AViT 0.245, CNextU-Net 0.353, TFNO 0.452 (100%); from frame 20 persistence wins every rollout |
| Heat transport (Nusselt number over 30 steps) | TFNO | Median |error| ~20% at both fractions; AViT carries too little heat (−17%, −40% at Ra 1e10); CNextU-Net unbiased to Ra 1e9 but scattered (49%); the released CNextU-Net +108% |
| Noisy inputs | CNextU-Net | Error ×1.47 at σ = 0.2 (one step, developed, 100%); TFNO ×1.62 and persistence ×1.56; AViT ×4.27 (×2.94 at 10%) |
| Calibrated uncertainty | CNextU-Net β-NLL ensemble (5 × 1 h) + split conformal | CRPS 26–32% below an MSE model's MAE; intervals too narrow along rollouts (90% → 73% by step 10) unless recalibrated per step or spread-scaled (0.87–0.94 at step 30); Ra 1e10 needs its own calibration |
| Many forecasts at Ra ≤ 1e8 instead of a solver | CNextU-Net, above a break-even | A coarse Dedalus grid matches CNextU-Net at Ra 1e6 (128 × 32, 16 s per rollout on one core) and 1e8 (256 × 64, 115 s); training pays off after ~86,000 and ~6,200 rollouts. No grid matches at 1e10 (with our time step 128× larger than the data's; section 13) |

Caveats for the whole table: two seeds per configuration; one 10% subset draw shared by the seeds; one-step training
only; fp32 for all (bf16 would speed up CNextU-Net 1.7× and AViT 2.2×); learning rate at the top of the searched grid.

### Final report draft (`reports/final.tex`, 2026-11-23)

* Mid-project template (owner): title page with the goal, seven one-line findings and the compact contents; no page
  limit; every extension (solver, Nusselt, noise, uncertainty) in the main text for now.
* Sections: 1 Data and methods (onset per trajectory); 2 pipeline check; 3 training setup and budgets; 4 accuracy
  (training, one step, data scaling, rollouts, field-wise, spectra, snapshots, Rayleigh number, heat transport);
  5 accuracy against cost (with billed compute); 6 numerical solver; 7 input noise; 8 uncertainty; 9 findings ("which
  model when", negative results, limitations); 10 conclusion. Appendices A–G: physical system, released TFNO, metric
  details, pattern correlation (added 2026-11-23), recipe (with reproducibility), resource accounting, issues.
* Every number comes from sections 11–15 or from `outputs/` (checked while drafting); new references (deep
  ensembles, β-NLL, conformal prediction, CRPS, rank histograms) checked online.
* Compiles with `tectonic --keep-logs final.tex` in `reports/`: 27 pages, no undefined references, one 0.6 pt overfull
  line. After the plan audit (section 16): 30 pages, no overfull lines.
* Consistency pass (2026-11-23, after section 16):
  * Every table recomputed from `outputs/`; all match:
    * one step, rollouts and field-wise (from `fraction_comparison.csv` and the evaluations);
    * Nusselt, solver, noise, the β-NLL ensemble and conformal widths (from their CSVs).
  * Text corrected where it claimed more than the results:
    * conclusion: TFNO is "fastest for single forecasts" (not "fastest to run") and "closest in heat transport"
      (not "the right heat transport");
    * conclusion: persistence wins only in "the nearly still first part of onset";
    * conclusion: the solver break-even is given as about 6,000 to 86,000 forecasts;
    * title-page finding 2: CNextU-Net is best "in developed convection" (over all windows AViT is lower).
  * Added: the width cost of spread-scaled conformal intervals for seed pairs, 1.4–1.6× the constant width one
    step ahead and 2.1–2.5× at step 30 (CNextU-Net 0.168 vs 0.112; 3.6 vs 1.7). The β-NLL predictive scale has no
    such cost (30% narrower than the MSE model's constant width). Added in Section 8 and the choice table.
  * README rewritten for the final state: the study as run, main findings, and how to reproduce from the HPC3 runbook
    to the compiled report.

### Two-column version (`reports/final_acl.tex`, ACL style; owner 2026-11-24)

* The ACL conference format (`acl.sty` and `acl_natbib.bst` from github.com/acl-org/acl-style-files, unchanged), option
  `preprint`: A4, two columns of 7.7 cm, Times, page numbers. The bibliography moved to `final_acl.bib` (author-year).
  `final.tex` (one column) is unchanged.
* Same text, tables and numbers as `final.tex`. Changes for the format:
  * the title page became an ACL title block and abstract (goal plus the seven findings), without the contents list;
  * the VRMSE display is split over two lines;
  * five citations were reworded so author-year citations do not nest parentheses;
  * Appendix G gained a one-line lead-in to its table;
  * appendices follow the references directly.
* The figures were not redrawn (owner). All 20 except the data-loader plot span both columns (`figure*`), scaled from
  their 6.5–6.9 in printed width to the 16 cm text width (0.92–0.98). The loader plot fits one column. Two tables fit one
  column (learning-rate search, compute billed); the other 20 span both.
* Compiles with `tectonic --keep-logs final_acl.tex` in `reports/` (tectonic runs BibTeX): 26 pages, no overfull lines
  or undefined references.
* Float layout (2026-11-24, owner: too much white space): float-only pages are made only when their floats fill 90% of the
  page (was 70%, which left pages 4, 7, 10, 12 and 13 16–28% blank); smaller groups go to the top of a text page. 26
  pages; the only blank band is the end of the last page.
* Section 4 had 14 full-width floats for about three pages of text, so they landed 2–4 pages after their first mention
  (owner, 2026-11-24: move secondary floats to the appendix). Five moved to a new Appendix E, "Additional Results"
  (`app:results`): the onset-aligned error (`fig:onset`), field-wise VRMSE (`tab:fields`), the spectra
  (`fig:spectra`), the Ra = 1e10 snapshots (`fig:snapshots10`) and Nu predicted against true (`fig:nusselt`). Their
  paragraphs stay in Section 4 with every number and now cite "Appendix Fig./Table". The training-curve figure and the
  one-step table are defined before Section 3's heading, the test-by-window and data-scaling figures before "One-step
  test error", and the rollout table and figure before "Ten times more data", so each can reach the page where it is
  discussed (a full-width float goes at the earliest to the page after its source). Main-body floats now land a mean
  1.6 pages after their first mention (2.5 before); the training curves and the one-step table sit at the top of page
  5, one page before Section 4's heading. Still 26 pages; appendices now A–H.
* 2026-11-24 (owner): `final_acl.tex` is now the final report. The one-column `final.tex` and its PDF moved to
  `reports/deprecated/`, unchanged. Its figure paths are relative to `reports/`, so it no longer finds its figures
  where it is; `deprecated/final.pdf` is the last full build (31 pages).
* Overleaf: upload `final_acl.tex`, `final_acl.bib`, `acl.sty`, `acl_natbib.bst` and the figures it includes,
  keeping `figures/final/` (a missing figure prints a "pending:" box instead of an error). Since 2026-12-01 every
  figure of the final report is in `figures/final/` (section 21). Built from
  those 25 files alone with tectonic: 26 pages, no placeholders. The source is plain ASCII with no XeTeX-only
  packages, so Overleaf's default pdfLaTeX should also work (not tested here).


## 16. Plan audit: the remaining WP4, WP5, WP6 and WP9 items (2026-11-23; no GPU time)

An audit against `docs/final_plan.md` and the professors' answers (D28) found every GPU job and the main deliverables
done, and these smaller analysis items missing; all are computed on the Mac from existing outputs and are now in
`reports/final.tex`. Code: `scripts/final_figures.py` (`onset_aligned`, `nusselt`, `uq_reliability`; helpers
`frames_from_onset`, `common_offsets`, `onset_end`), `rbbench.uq_analysis` (`predicted_std`, `reliability`,
`window_coverage`) and `scripts/uq_findings.py` (five new tables). Tests in `tests/test_final_figures.py` and
`tests/test_uq_analysis.py`; 211 pass, smoke passes.

### Error aligned at each trajectory's onset (WP4 step 4; `fig_onset_aligned`)

* Measure: per Ra, the first window start at which the mean one-step VRMSE over the regime's 35 trajectories falls
  below 2 × its median in developed convection, counted from frame 0 and from t_on (`onset_end`).
* CNextU-Net 100% / 4 h: from frame 0 at 59 / 44 / 34 / 30 / 26 (Ra 1e6 … 1e10); from t_on at −9 / −10 / −14 / −19 /
  −22. 10%: 59…25 and −9…−22. TFNO −12 … −31, AViT −9 … −28. Released CNextU-Net: 63…27 from frame 0, −6 … −19
  from t_on. Alignment cuts the spread over Ra from ~33–36 frames to ~13; a residual trend remains (the error ends
  earlier relative to t_on at high Ra: ~20 low-error onset windows per trajectory at 1e10, ~10 at 1e6).
* Every model beats persistence from 17–23 frames before t_on (CNextU-Net −21, TFNO −18, AViT −22/−23, released
  −17), so persistence's onset win comes from the earliest, nearly still frames.
* Second rise after t_on, while convection grows: minimum at d ≈ −3 … −9, peak 9–16 frames after t_on. Rise:
  CNextU-Net +40% / +36% (10% / 100%), TFNO +32%, AViT +90% / +70%, released +36%. Persistence peaks 14 frames after
  t_on (0.314); per trajectory its peak is a median 16 frames after t_on (IQR 10–23).
* Test t_on per Ra: median 60 / 54 / 48 / 49 / 49 (ranges 51–78, 46–64, 43–63, 42–61, 41–58).
* Rollout relabelling (WP4 step 4): none needed; test t_on is 41–78, so starts 20 / 80 / 140 are onset / developed /
  developed for every trajectory.

### Heat transport: predicted against true, 1 h, and the truth's spread (WP5; `fig_nusselt`, Table 7)

* One-hour medians per Ra (signed): CNextU-Net 10% +204 / +363 / +673 / +926 / +1026% (all +545%, |err| 548%);
  100% +38 / +83 / +163 / +214 / +292% (+133%, 153%). TFNO 10% +9 / +38 / +35 / −5 / −43% (+21%, 91%); 100% −2 / +28
  / +60 / +34 / +43% (+29%, 48%). AViT 10% −2 / +18 / +30 / +34 / +20% (+14%, 35%); 100% −14 / −10 / −27 / −55 / −62%
  (−28%, 44%).
* Correction: the draft said TFNO and AViT "stay within about ±30%" after one hour. That holds only for the all-Ra
  median bias; per Ra they reach +60% and −62%, and their median |error| is 35–91%.
* Negative heat transport: the lower quartile of the predicted rollout-averaged Nu is negative for AViT 100% / 1 h at
  Ra 1e9 (−6.7) and 1e10 (−73) and TFNO 10% / 1 h at 1e10 (−16): over a quarter of those rollouts carry heat
  downwards.
* Spread of the truth: the middle 50% of the 70 true rollout averages per Ra is 7.2–8.4, 11.9–14.8, 20.3–26.5,
  40.9–50.7, 88.2–115.9 (−12% to +21% of the median; mostly the Pr dependence). Within one trajectory, the true
  average from frame 140 differs from that from frame 80 by a median of +3% (median |change| 15%, IQR −14% to +15%;
  at Ra 1e10 up to −629% / +422%, where the instantaneous flux swings widely). Errors of ~15% are within the truth's
  own variation.

### Solver: the released CNextU-Net's matches (WP6; Section 6 text)

* Matching grids against the released CNextU-Net: 128 × 32 (Ra 1e6), 192 × 48 (1e8), none (1e10), the same as against
  our 10% model. On the 30 solver rollouts the released model is better than ours one step ahead at 1e8 and 1e10
  (0.0205 vs 0.0290; 0.0771 vs 0.0990) but not at 1e6 (0.0121 vs 0.0107), and worse at steps 10 and 30 in every
  regime. Break-even of our 10% CNextU-Net at Ra 1e8 (192 × 48): ~12,900 forecasts.

### Uncertainty: reliability, coverage per window and by Ra, CRPS per field, variance by regime (WP9)

* Reliability (`uq_reliability.csv`; predicted std = sqrt(c var_ep + var_al), the spread-skill definition; deciles,
  four fields pooled, normalised):
  * β-NLL ensembles, one step: RMSE rises 46× (10%) and 54× (100%) from the lowest to the highest decile; RMSE / std
    0.45–0.54 in the lowest decile (too wide where the flow is easy), 0.93–0.94 in the highest.
  * Step 10: RMSE / std 1.3–1.7 in every decile (too narrow), resolution 12–13×; step 30: 1.9–2.1 at the bottom, 0.91–0.96
    at the top.
  * Seed pairs, one step: RMSE rises 7.8–8.9× (CNextU-Net), 9.4–11.9× (AViT), 5.3–5.6× (TFNO); with two members the
    spread is often ~0 by chance, so RMSE / std is 43–58 in the lowest decile and 1.2–2.1 in the highest. Rollout step
    10: resolution 3–7×.
* Coverage by Ra (`uq_coverage_by_rayleigh.csv`; 90%, one step, pooled q-hat from validation):
  * constant width (4 h, 100%): Ra 1e6 0.989 / 0.989 / 0.992 (CNextU-Net / TFNO / AViT), Ra 1e10 0.755 / 0.805 /
    0.780; persistence 0.968 → 0.848;
  * scaled by the seed spread: 0.932 / 0.944 / 0.941 → 0.836 / 0.851 / 0.839; β-NLL predictive scale 0.924 → 0.868;
    the β-NLL Gaussian intervals (no calibration) 0.971 → 0.946;
  * rollout step 10 (per-step q-hat): constant 0.96 → 0.84–0.85 (CNextU-Net, TFNO), 0.93 → 0.89 (AViT); spread 0.91–0.93
    → 0.87; persistence 0.90 at every Ra.
* Coverage per window (`uq_coverage_per_window.csv`; each window's share of its 128 points × 4 fields inside the 90%
  interval):
  * one step, constant width: mean 0.90 but 10th percentile 0.67–0.70, 18.6–20.9% of windows below 0.8 (developed
    convection 25–29%, onset 1–2%);
  * spread-scaled: 10th percentile 0.82–0.84, 1.7–4.3% below 0.8; β-NLL predictive scale 0.83, 1.3%;
  * rollout step 10 from developed flow: constant 11–15% of windows below 0.8, spread 0–0.9%, β-NLL predictive 2.6%;
    the uncalibrated Gaussian mixture 84% (its coverage is 0.73).
  * 10% runs: the same picture (e.g. CNextU-Net 10% constant 18.6% / spread 4.3% below 0.8).
* CRPS per field against the MSE point forecast's absolute error (`uq_crps_fields.csv`; β-NLL / MSE pair, same
  fraction):
  * 100%: one step developed b 0.723, p 0.759, u 0.712, w 0.718 (24–29% lower; pressure least); onset 0.79–0.84;
    step 10 0.68–0.76; step 30 b 0.603, p 0.707, u 0.685, w 0.686 (29–40% lower; buoyancy most).
  * 10%: one step developed 0.72–0.76; step 30 0.67–0.72.
* Variance parts by phase and Ra (`uq_variance_by_group.csv`; β-NLL, one step, field mean):
  * aleatoric share in developed convection 0.86 / 0.86 / 0.89 / 0.91 / 0.93 (Ra 1e6 … 1e10, 100%), during onset
    0.91–0.95; buoyancy the most aleatoric field (94%).
  * from Ra 1e6 to 1e10 (developed, 100%): var_al ×17 (0.00135 → 0.0229), var_ep ×8 (0.00022 → 0.0018), MSE ×21
    (0.00099 → 0.0212); spread-skill 1.31 → 1.10 (developed), 1.47 → 1.04 (onset). Onset horizontal velocity is the
    widest (spread-skill 1.53).
  * Seed pairs, developed: epistemic variance grows 4–37× from Ra 1e6 to 1e10; spread-skill 0.69–1.16 at 1e6,
    0.34–0.67 at 1e10 (most under-dispersed at high Ra); more data lowers the seed variance at every Ra (AViT −57% to
    −74%).

### Reading

* The per-trajectory onset cut aligns the regimes about 2.5× better than a fixed frame, and confirms the validation
  choice (D29): the onset error ends before t_on(0.1) in every regime.
* A spread-based scale is what makes conformal intervals useful beyond their average: with constant width a fifth of
  the windows are badly covered and coverage tracks the Rayleigh number; scaling by two seeds or the ensemble fixes
  most of both without retraining.
* The ensemble's predicted std is informative (deciles span ~50× in error) but mis-scaled: too wide in calm regions,
  too narrow along rollouts.

### Pattern correlation (D27; owner 2026-11-23: in an appendix of the final report)

Source: the uncertainty evaluation pass (`outputs/uq/<ensemble>/test/members.parquet`), every four-hour checkpoint of
both fractions and persistence, clean inputs, the 525 cohort rollouts. Tables `uq_correlation.csv` (per member,
start group, step) and `uq_correlation_time.csv` (D27 high-correlation time), figure `fig_correlation`, report
Appendix D (`tab:corr`).

* Agreement with the core evaluation (100% runs, which computed it with `CORRELATION=1`): the step means of correlation
  and VRMSE from frames 80/140 agree within 0.001. Single rollouts differ, by up to 0.17 in VRMSE: different batching
  gives floating-point differences that chaotic rollouts amplify.
* Developed flow (from 80, 140), seed mean, field-mean r at steps 1 / 10 / 30 and first step below 0.95 / 0.9 / 0.8:

  | Model | Data | r at steps 1 / 10 / 30 | First step below 0.95 / 0.9 / 0.8 |
  |---|---|---|---|
  | CNextU-Net | 10% | 0.997 / 0.966 / 0.866 | 13 / 22–23 / >30 |
  | CNextU-Net | 100% | 0.997 / 0.969 / 0.871 | 14 / 24 / >30 |
  | TFNO | 10% | 0.990 / 0.946 / 0.838 | 10 / 18 / >30 |
  | TFNO | 100% | 0.990 / 0.949 / 0.846 | 10 / 19 / >30 |
  | AViT | 10% | 0.994 / 0.861 / 0.686 | 5 / 8 / 15 |
  | AViT | 100% | 0.996 / 0.857 / 0.656 | 5 / 8 / 14 |
  | Persistence | – | 0.962 / 0.769 / 0.701 | 2 / 3 / 8 |

  * At step 30, buoyancy r is 0.92 / 0.92 / 0.89 / 0.90 / 0.88 / 0.87, persistence 0.86.
  * Horizontal velocity r is 0.80 / 0.80 / 0.76 / 0.77 / 0.43 / 0.38, persistence 0.52.
  * Share of rollouts with r > 0.8 at step 30: 77 / 77 / 66 / 70 / 18 / 12%, persistence 29%.
* The same ranking as VRMSE. Every model keeps about the true variance: per rollout and field, the median of
  VRMSE² / (2(1 − r)) is 0.97–1.05 at steps 1, 10 and 30 (AViT's horizontal velocity 0.86–0.89 at step 30). So the two
  measures carry nearly the same information, and the double penalty favours no family. Inferring an amplitude
  ratio from VRMSE and r is ambiguous (two roots) and was not used.
* Onset (from frame 20):
  * field-mean r at step 1 is 0.78–0.83 for the models, against 0.98 for persistence;
  * buoyancy and pressure ≥ 0.998, but horizontal velocity 0.45–0.60 and vertical 0.65–0.74 (persistence 0.97);
  * the models get the pattern of the first motion wrong, not only its scale;
  * at step 30, CNextU-Net 0.61 = persistence 0.61, TFNO 0.48–0.49, AViT 0.41.
* More data changes r at step 30 by at most 0.03 (AViT −0.03).


## 17. The Well's 2-D AViT attends only along y (owner question, 2026-11-24; no GPU time)

Question: why AViT's predictions look fractured into rectangles while CNextU-Net and TFNO look smooth, and whether our
AViT and its use are correct.

* **Upstream bug.** In `AxialAttentionBlock` (the_well `e63dec8`, unchanged on master as of 2026-11-24), the 2-D path's
  second permutation is `"b h he w c -> b h w he c"`, applied to q, k, v already in the first pass's layout. The second
  `scaled_dot_product_attention` therefore runs over the 6 heads (sequence axis `he`), not over `h`. With our layout
  (`h` = x, 512 px, 32 tokens; `w` = y, 128 px, 8 tokens) every attention block mixes a token only with the 8 tokens in
  its own column (same x). The 3-D path chains its three permutations correctly.
  * Check (one block, hidden 432, 32 × 8 tokens; a random vector added to token (5, 3), since a constant shift is removed
    by the block's LayerNorm): the 7 other tokens with x-token 5 change by ≥ 0.097, the tokens of its row by exactly 0.
    With the fix the row is reached too (31 tokens, up to 0.136). The 3-D block reaches the expected 10 tokens.
    `tests/test_avit_fix.py` pins both, through a single block and through the model's own blocks.
  * Patch embedding and decoder are non-overlapping strided (transposed) convolutions, so each 16 × 16 output tile
    depends only on its own token. The only coupling between x-strips is GroupNorm's global statistics: in the full
    model (untrained weights, layer scale 1) a change to one input patch moves the output in its own 16-px x-strip 47×
    more than in the other 31.
  * So each 16-pixel-wide vertical strip of the domain is predicted from itself; a plume crossing a strip edge is
    invisible to the strip it enters.
  * Not reported upstream (GitHub issue search for "avit": one unrelated issue, #41).
* **Seen in our predictions** (`outputs/visuals/` snapshot files: Ra = 1e8 and 1e10, 10% and 100%, 4 h, seed 0, steps
  1–30 from frame 80; buoyancy, 8 rows next to each wall dropped):
  * Seam ratio (mean |jump| across 16-px patch boundaries over the mean jump elsewhere): AViT 2.4–3.2 across the
    x-boundaries at step 1, growing to 7.2–12.9 at step 30 (6.3–10.8 at step 20); across the y-boundaries 0.6–1.1, like the truth (0.7–1.1).
    CNextU-Net and TFNO stay 0.6–1.2 in both directions.
  * One-step error at strip edges (x mod 16 ∈ {0, 15}) over strip centres (6–9): AViT 1.35–1.87, CNextU-Net 1.03–1.11,
    TFNO 0.97–1.00; along y AViT 1.04–1.12.
  * Reading: the fractured look is the missing x-mixing, not the patching as such (seams along y are absent). It is
    small one step ahead, which is why AViT's one-step VRMSE is still second best, and it compounds in rollouts: the
    seams are fed back as input, so AViT degrades fastest (crosses persistence after 21–25 steps).
* **Our use matches upstream.** `compare_upstream.py` (2026-11-08) found our rollouts identical to upstream's for
  every Well model (max abs diff 0.0); the adapter stacks time and fields into channels as upstream's channels-last
  formatter does; evaluation calls `model.eval()` (no dropout or batch norm in these models, drop-path 0). Our AViT
  results are therefore The Well's AViT as released, which is not a full axial ViT.
* **Fix:** second pass `("b h he w c -> b w he h c", "b w he h c -> b h w (he c)")`. Same parameters
  and state-dict keys; checked to mix along both axes. Applying it means retraining the four AViT core runs (10% / 100%
  × 2 seeds, 4 h; with `STAGE_DATA=1` for the 10% runs too, about 6 h held each) and re-evaluating them: about 26
  GPU-hours, ~1,000–1,100 SU at the ~40 SU per GPU-hour billed so far. Owner decision (rule 1).
* **Owner (2026-11-24): option 3 (D32).** The four AViT core runs stay as "AViT as released"; `avit_fixed` (same model,
  sizes and recipe, attention fixed; `rbbench.models.well_models.fix_axial_attention`) is trained on the same four
  configurations (`tasks/train_avit_fixed.jsonl`), evaluated on test at 1 h and 4 h, its seed pairs through the noise
  and uncertainty evaluation (`tasks/uq_ensembles.json` 11, 12), and drawn in the flow snapshots
  (`cluster/README.md` section 12). The learning rate stays 1e-3 (not searched again), so the comparison isolates
  the fix. `rbbench aggregate` takes both manifests. The owner reports the bug upstream
  (`docs/upstream_issue_avit_axial.md`; its reproduction prints 4 tokens reached, 11 with the fix).
* **Upstream issue opened by the owner (2026-11-24):** https://github.com/PolymathicAI/the_well/issues/111 (open). Its
  text says the seams grow to "6–13 times after 30 rollout steps"; the exact step-30 range is 7.2–12.9.
* **Final report** (`reports/final_acl.tex`, 2026-11-24, owner): new Appendix C "AViT's Attention in The Well's Code"
  (`app:avit`: the error, the one-block check, `tab:avitseams` with the seam and edge-error ranges above, the fix,
  issue #111, and that a corrected AViT is being trained); abstract finding (7); one sentence each in Models (with the
  issue link), the model-table caption, "What the predictions look like" (strips, not patch artifacts), the choice
  table, Limitations (g) and the Conclusion; a row in the issues table. The corrected AViT's results are to be added
  to Appendix C when the runs finish. 27 pages, clean build.
* **HPC3:** `bbed250` pushed 2026-11-24 (HPC3 `main` and the new files checked equal). Jobs: `cluster/README.md`
  section 12.
* **First corrected-AViT result (pulled 2026-11-24, 21:15 PST).** Of the training array 59995682 (`--array=0-3`), only
  task 2 (`avit_fixed/f100/s0/6c29b7ad-b866532f`) ran: it trained its 4 h in one attempt on hpc3-gpu-l54-04 (73,201
  steps; 13:28–18:30 PST, ~5.0 h held; copy to local disk 3.6 min; data waits 1,625 s, checkpoint saves 720 s; peak
  9.0 GB allocated). Its test evaluation (59995686_2, with correlation) passed: cohort 0e6dc760, physics audit passed,
  525 rollouts, 1,873 s. Tasks 0, 1 and 3 left no log and no run folder: `sacct` (owner) gives `FAILED 0:53` at
  13:26:54–59, after 0–2 s, on hpc3-gpu-l54-04 and -06, the `/pub` launch failure of 11-22 (third time). Task 2
  started on l54-04 5 s later and ran, so the failure is momentary, not a node. Resubmitted as array 60009171 (0, 1, 3)
  with `aftercorr` evaluations and `afterok` UQ and 10% snapshots; pending at submission. The dependent jobs started anyway (`afterany`) and stopped within a minute on
  "has not finished training": evaluations 0, 1, 3 and UQ ensembles 11, 12. The 10% snapshots (59995688) were
  drawn without the fixed AViT; the 100% snapshots (59995689) include it.
  * Test, 100% data, seed 0 (one-step split at each trajectory's onset; rollouts from frames 20 / 80 / 140):

    | Model | Budget | One-step all | Onset | Developed | VRMSE at step 30 (20 / 80 / 140) | Below 1 through step 30 | Correlation at step 30 |
    |---|---|---|---|---|---|---|---|
    | CNextU-Net | 4 h | 0.129 | 0.351 | 0.0486 | 1.95 / 0.52 / 0.40 | 0.88 | 0.78 |
    | TFNO | 4 h | 0.202 | 0.461 | 0.107 | 2.05 / 0.57 / 0.44 | 0.74 | 0.73 |
    | AViT as released | 4 h | 0.112 | 0.245 | 0.0636 | 5.57 / 0.83 / 0.70 | 0.61 | 0.58 |
    | **AViT fixed** | 4 h | **0.091** | **0.224** | **0.0423** | **1.59 / 0.33 / 0.26** | **0.95** | **0.84** |
    | CNextU-Net | 1 h | 0.481 | 1.595 | 0.075 | 2.58 / 0.93 / 0.83 | 0.59 | 0.52 |
    | TFNO | 1 h | 0.525 | 1.623 | 0.125 | 2.21 / 1.27 / 1.12 | 0.25 | 0.60 |
    | AViT as released | 1 h | 0.500 | 1.651 | 0.0805 | 5.06 / 0.90 / 0.76 | 0.59 | 0.58 |
    | **AViT fixed** | 1 h | **0.325** | **1.042** | **0.0636** | **1.58 / 0.58 / 0.49** | **0.73** | **0.75** |

  * Reading (one seed, 100% only, so not yet a ranking): with the fix, AViT is the best of the four on every measure,
    at both budgets: developed one-step 0.042 vs CNextU-Net's 0.049 (−13%) and 0.064 as released (−33%); from developed
    flow its step-30 error is 0.33 / 0.26, about two thirds of CNextU-Net's 0.52 / 0.40 and under half of AViT as
    released. The rollout from frame 20, where AViT as released was the worst model (5.57), is now the best (1.59).
    Same speed as released (5.6 ms per frame at batch 1) and memory (9.0 GB in training).
  * Seams (same calculation as `tab:avitseams`, buoyancy, frame 80, 100%, seed 0; Ra = 1e10 / 1e8): across x-strips
    AViT fixed 1.35 / 1.27 at step 1 and 1.39 / 1.16 at step 30, against 2.93 / 2.44 and 7.17 / 9.68 as released (true
    flow ~1). A mild seam remains from the per-patch embedding and decoder, but it no longer grows along the rollout.
* **All corrected-AViT jobs complete (checked 2026-11-25, 08:45 PST; pulled).** Array 60009171 (rows 0, 1, 3) started
  on the paid partition with no launch failure: rows 0 and 1 on hpc3-gpu-l54-04 side by side, row 3 on l54-05. Each
  trained its 4 h in one attempt (73,795 / 73,234 / 72,744 steps). Evaluations 60009172_0, 1, 3 (with correlation),
  UQ 60009173_11, 12 (valid and test) and the 10% snapshots 60009174 (now with `avit_fixed`) completed. Checks: every
  `EVAL_COMPLETE` has cohort 0e6dc760, physics audit passed, 525 rollouts and 34,300 windows; every `UQ_COMPLETE` has
  121,625 test / 24,325 valid rows and no non-finite values.
  * Time held per run (log timestamps): 10% s0 6.6 h, 10% s1 6.5 h, 100% s0 5.1 h, 100% s1 5.3 h; about 23.4 GPU-h of
    training. Data waits 7,946 / 6,616 / 1,625 / 1,113 s. The two 10% runs waited ~2 h each although they read from
    local disk; they shared one node (cause not examined; not charged to the budget clock). Evaluations ~0.5 h each,
    UQ 0.57 / 0.55 h. Final cost from `sacct` (pending).
  * Test, mean of 2 seeds (one-step split at each trajectory's onset; step-30 VRMSE from frames 20 / 80 / 140; share
    of rollouts below VRMSE 1 through step 30). Seed spread of the developed one-step error ≤ 0.0035 for every row.

    | Budget, data | Model | One-step all | Onset | Developed | Step 30 (20 / 80 / 140) | Below 1 |
    |---|---|---|---|---|---|---|
    | 4 h, 10% | CNextU-Net | 0.136 | 0.370 | 0.0505 | 1.78 / 0.53 / 0.40 | 0.89 |
    | | TFNO | 0.209 | 0.480 | 0.111 | 1.79 / 0.59 / 0.45 | 0.75 |
    | | AViT as released | 0.134 | 0.294 | 0.0761 | 5.42 / 0.80 / 0.65 | 0.63 |
    | | **AViT fixed** | **0.097** | **0.241** | **0.0447** | **1.52 / 0.36 / 0.28** | **0.92** |
    | 4 h, 100% | CNextU-Net | 0.130 | 0.354 | 0.0489 | 1.78 / 0.52 / 0.40 | 0.88 |
    | | TFNO | 0.199 | 0.452 | 0.107 | 1.89 / 0.57 / 0.44 | 0.77 |
    | | AViT as released | 0.112 | 0.245 | 0.0636 | 5.64 / 0.83 / 0.69 | 0.61 |
    | | **AViT fixed** | **0.091** | **0.223** | **0.0425** | **1.32 / 0.34 / 0.26** | **0.96** |
    | 1 h, 10% | CNextU-Net | 0.728 | 2.511 | 0.0783 | 3.60 / 1.09 / 1.04 | 0.34 |
    | | TFNO | 0.473 | 1.442 | 0.120 | 2.67 / 0.90 / 0.78 | 0.60 |
    | | AViT as released | 0.394 | **1.244** | 0.0846 | 4.68 / 1.11 / 0.98 | 0.34 |
    | | **AViT fixed** | **0.384** | 1.266 | **0.0623** | **1.63 / 0.61 / 0.49** | **0.76** |
    | 1 h, 100% | CNextU-Net | 0.456 | 1.503 | 0.0751 | 2.78 / 1.00 / 0.86 | 0.50 |
    | | TFNO | 0.491 | 1.494 | 0.126 | 3.58 / 1.23 / 1.09 | 0.23 |
    | | AViT as released | 0.456 | 1.485 | 0.0804 | 5.26 / 0.97 / 0.85 | 0.52 |
    | | **AViT fixed** | **0.378** | **1.233** | **0.0658** | **1.31 / 0.64 / 0.55** | **0.74** |

  * Reading: with the fix, AViT is the best of the four models in every cell but one (onset at 1 h, 10%, where AViT as
    released is 2% lower), at both data fractions and both budgets. In developed flow at 4 h it is 11–13% below
    CNextU-Net and 33–41% below AViT as released. From developed flow its step-30 error is about two thirds of
    CNextU-Net's, and from onset (frame 20), where AViT as released was by far the worst (5.4–5.6), it is now the best
    (1.3–1.5). It also leads after 1 h, where its rollouts are the most stable (74–76% below 1 against at most 60%).
    The large data effect of AViT as released (−16.5% developed, 10% → 100%) mostly disappears: the fixed AViT gains
    5% (0.0447 → 0.0425), like CNextU-Net (3%). So part of that "gain from data" was compensating for the missing
    x-mixing. The study's conclusions about AViT (rollouts degrade fastest, patch artifacts, largest data gain) belong
    to The Well's implementation, not to axial attention.
  * Seams over the four snapshot cases (same calculation and cases as `tab:avitseams`, whose rows for the true flow,
    CNextU-Net, TFNO and AViT as released it reproduces exactly): AViT fixed across x-strips 1.27–1.40 at step 1 and
    1.16–1.39 at step 30 (as released 2.44–3.16 and 7.17–12.87); across y 0.90–1.07 and 0.84–1.02. A mild seam from the
    per-patch embedding and decoder remains, but it no longer grows along the rollout. The edge/centre error ratio was
    not recomputed (my quick recomputation did not reproduce the table's AViT values, so the method differs).
* **Incident (2026-11-25, Mac only):** the full `cluster/pull.sh` replaced the Mac's final `outputs/sacct_skose.txt`
  (owner's export of 11-23, whole project) with HPC3's older copy of 11-11; rsync replaces any file whose time or size
  differs. Nothing is lost: `outputs/findings/sacct_jobs.csv` and `sacct_summary.csv` (parsed from the 11-23 export, 228
  jobs) are backed up in `outputs/archive/sacct_2026-11-23/`, and a new export is needed anyway for the fixed-AViT
  cost. `pull.sh` now passes `--update`, so a pull never replaces a newer local file. Do not rerun `scripts/findings.py`
  before the new export is in place, or its `sacct` tables would be rebuilt from the 11-11 copy.
* **Final `sacct` (owner, pulled 2026-11-25 08:59 PST; `outputs/sacct_skose.txt`, 249 jobs, none running).** The
  fixed-AViT work (submitted from 2026-11-24 12:00): training 7 jobs, 23.41 GPU-h, 936 SU (three of them the 0:53
  launch failures, 2 s each); evaluation 7 jobs, 1.41 GPU-h, 56 SU (three stopped in under a minute on "has not
  finished training"); UQ 4 jobs, 1.23 GPU-h, 49 SU; snapshots 3 jobs, 0.07 GPU-h, 3 SU. In all 26.1 GPU-h, 1,045 SU,
  within the approved ~26 GPU-h / 1,000–1,100 SU; failed jobs cost 3.5 SU. Project total: 172.5 GPU-hours (154.1
  paid), 6,156 SU. `findings_figures.training_purpose` now files `train_avit_fixed` as "AViT (fixed) runs".
* **Report: the corrected AViT in the main text (owner, 2026-11-25).** The owner: the bugged AViT goes to the
  appendix, the corrected one into the main paper (results tables, figures, choice table, abstract, conclusion).
  * Pipeline: `rbbench aggregate --tasks tasks/train.jsonl tasks/train_avit_fixed.jsonl --tables outputs/tables
    --figures outputs/figures` (32 of 32 evaluations); `findings_figures.CORE_MANIFESTS` puts `train_avit_fixed` in
    every core evaluation (fraction comparison, Nusselt, solver comparison), `report_figures.main` keeps the
    mid-project figures on the 12 core runs; `final_figures.main_runs` / `use_main_style` draw CNextU-Net, TFNO and
    the corrected AViT, labelled "AViT" in AViT's colour, and the new appendix figure `fig_avit_fix` (snapshots of
    the true flow, AViT as released and corrected; rollout error; share below VRMSE 1). Fixed on the way: the
    UQ-ensemble name parser (`avit_fixed_f010…` read as fraction "ixe"), and the spectra legend, which read
    "(ours, (c))" in the previous report because a loop variable overwrote `tag`. Tests:
    `tests/test_avit_fixed_findings.py`.
  * Every number for the corrected AViT was recomputed with the method that reproduces the report's existing values
    (one-step, rollouts, fields, paper protocol, Nusselt per Ra, per-Ra error, spectra, onset alignment, noise, seed
    pairs, conformal widths, shifts, conditional coverage, reliability, correlation). New results worth noting:
    * paper-protocol rollouts from frame 0: 8 / 19 (10%) and 6 / 13 (100%) over steps 6–12 / 13–30, the only model
      below the paper's ">10";
    * Nusselt median |error| 7% / 5% at 4 h (TFNO 20–21%), 30–32% at 1 h; at 1 h and 10% data, a quarter of its
      Ra = 1e10 rollouts have negative Nu (as TFNO's);
    * per Ra: best at every Ra after 30 steps; one step ahead better than the released CNextU-Net at Ra 1e6, 1e7,
      worse from 1e8 on;
    * noise: degrades a little faster than CNextU-Net (×1.68–1.74 vs ×1.46–1.47 at σ 0.2), so most accurate up to
      σ 0.1 and level at 0.2;
    * solver: against AViT 100% / 4 h the match at Ra 1e8 is only 512 × 128 (510 s per rollout; break-even ~1,500
      forecasts at 206.5 SU training), 128 × 32 at 1e6, none at 1e10;
    * conformal widths 0.10 one step, 1.2–1.3 at step 30, the narrowest; constant-width coverage more uneven by Ra
      (0.74 at 1e10, 18% of windows below 0.8 at step 10) because its error varies more with Ra;
    * correlation 0.93 at step 30 from developed flow, never below 0.9; 91–92% of rollouts end above 0.8.
  * Edge/centre error ratio for the corrected AViT: 1.06–1.24 (x), 1.07–1.25 (y), from the normalised absolute error
    of all four fields, a definition that reproduces the table's other rows within 0.03 (the original script was not
    kept).
  * Report: abstract findings (2), (3), (5), (7); Models paragraph and model table; headline table (the AViT-vs-
    CNextU-Net reversal no longer exists; replaced by our AViT against the released CNextU-Net); Tables test, rollout,
    Nusselt, resources, compute, noise, conformal, uqcond, choice, fields, corr, time; all of Section 4's prose,
    Sections 5–10 where AViT appears; solver section gains the AViT match. Appendix C now holds AViT as released:
    the seam table gains a corrected row, `tab:avitfix` (as released → corrected on 13 measures) and `fig_avit_fix`,
    and a paragraph on what the correction changes (the large data gain and the noise fragility of the version as
    released came from the error). The data-loader figure became a half-width `figure*` so it shares the last page
    with the issues table. 29 pages, no overfull boxes or undefined references.
* **Upstream pull request (2026-11-30):** [PolymathicAI/the_well#112](https://github.com/PolymathicAI/the_well/pull/112)
  fixes issue #111. Branch `fix-avit-2d-axial-attention` on the owner's fork, one commit on master aac88c0: the
  one-line permutation fix (same as `fix_axial_attention`), plus `test_axial_attention_mixes_along_every_axis` in
  `tests/models/test_transformer.py` (2-D and 3-D; one perturbed token must reach exactly its axis-aligned lines).
  On unfixed master the 2-D case fails (4 of 11 tokens) and 3-D passes; with the fix all 38 tests in the file pass;
  ruff 0.6.4 check and format pass. Awaiting review.

## 18. TFNO audit: no implementation bug (owner question, 2026-11-25; no GPU time)

Question: CNextU-Net and AViT look realistic, TFNO does not; is TFNO buggy, as AViT was? Checked like AViT
(probe scripts in the session scratchpad: `tfno_probe.py`, `tfno_passband.py`; full-size model, random init, CPU).
* **Code path.** The Well's wrapper (`the_well/benchmark/models/tfno`, e63dec8) repeats neuraloperator 0.3.0's
  `FNO.forward` line for line (lifting, optional padding, 4 Fourier blocks, projection), adding only optional
  gradient checkpointing; the block output is assigned (the paper-era bug, fixed in e4301602, is not in our pin).
  Each block is the standard σ(Kx + Wx): spectral convolution plus a linear 1 × 1 skip, GELU between blocks.
  Configuration as released: modes 16 × 16, hidden 128, Tucker with rank 1.0, no domain padding, 19,276,556
  parameters; the released checkpoint loads bitwise into it (2026-11-07) and our forward equals upstream's
  (`compare_upstream.py`, max diff 0.0).
* **Spectral layer.** After `rfftn` and `fftshift` it keeps x indices 248–263 of 512 (n = −8 … 7) and the one-sided
  y modes 0–8 of 65; the second `fftshift` before `irfftn` (where `ifftshift` is meant) is identical for even
  sizes. Probed with single Fourier modes: exactly these 144 modes pass (energy gain 0.14 at init), each stays at
  its own frequency (share 1.0), every other mode is blocked (gain ~1e-16).
* **Equivariance.** A circular shift of the input along x or y shifts the output identically (max rel diff 1.3e-6):
  no positional input, and y is treated as periodic, so the hot bottom wall and the cold top wall are neighbours.
* **Gradients.** All 19.28M parameters receive one.
* **Where its error is.** One step ahead, its buoyancy error near the walls relative to the interior is like the
  others' (wall/interior RMSE 0.80; CNextU-Net 0.93, AViT 0.88). After 30 steps from frame 80 (snapshot files, 4 h,
  seed 0, Ra 1e8 / 1e10, 10% / 100%) it is too warm in the bottom 12 rows (buoyancy bias +0.18 to +0.52, RMSE
  0.23–0.58) and too cold in the top 12 (−0.05 to −0.10), against biases within ±0.05 for CNextU-Net and AViT: the
  warm bottom layer of its snapshots. With section 3's scale split (87–95% of the true one-step change in buoyancy
  and w lies above its mode cutoff; TFNO removes ~50–56% of persistence's fine-scale buoyancy error, CNextU-Net
  96%), and its plateau after ~1.5 h (dedicated 1 h runs equal the 4 h runs), this points to the configuration:
  coarse spectral mixing (shortest wave 64 px in x, 16 rows in y) and a periodic treatment of a wall-bounded
  direction, not to a code error.
* Not shown: that more modes or y padding would fix it (the 1 h test of section 3, ~50–60 SU, not run).

## 19. The released checkpoints rolled out, for the appendix (owner, 2026-11-30 / 12-01)

* Job 60191285 (`visualize_cpu.sbatch`, `VIS_ARGS="--released cnext_unet tfno"`, paid `gpu`, class account, commit
  a1a3cf6) completed on hpc3-gpu-16-01, one attempt; a few minutes of one GPU (exact elapsed not pulled; the
  project totals of section 15 / 17 do not include it, <0.1 GPU-hour).
* Files: `outputs/visuals/released_rayleigh_benard_Rayleigh_{1e8,1e10}_Prandtl_1__0__s080.npz` (18.5 MB each). Checked:
  pinned revisions and SHA-256 (CNextU-Net c5fa0f7a / 4d02a86e, TFNO 7d351350 / 19ff9046), the released TFNO with the
  paper-era forward (Fourier blocks skipped, as evaluated in the pipeline check), all values finite, true flow and last
  input byte-identical to our 100% snapshot files of the same rollouts.
* Buoyancy VRMSE (physical fields, this one rollout from frame 80), steps 1 / 3 / 6 / 12 / 20 / 30:

  | Ra | Released CNextU-Net | Released TFNO | Persistence |
  |---|---|---|---|
  | 1e8 | 0.032 / 0.071 / 0.143 / 0.283 / 0.401 / 0.477 | 0.279 / 0.402 / 0.463 / 0.540 / 0.587 / 0.645 | 0.310 / 0.454 / 0.497 / 0.550 / 0.615 / 0.554 |
  | 1e10 | 0.178 / 0.274 / 0.364 / 0.509 / 0.540 / 0.627 | 0.422 / 0.527 / 0.599 / 0.654 / 0.710 / 0.794 | 0.463 / 0.589 / 0.664 / 0.709 / 0.696 / 0.679 |

* Reading: one step ahead the released TFNO's error map nearly repeats persistence's (a per-pixel map that changes each
  value a little and moves nothing); repeated along the rollout it breaks the field into sharp-edged patches by step 12
  and ends less accurate than persistence at step 30. The released CNextU-Net is accurate one step ahead and keeps a
  coherent, smoothed plume structure. Field-mean VRMSE at step 30: CNextU-Net 0.571 / 0.713, TFNO 0.873 / 0.968.
* Figures: `reports/figures/final/fig_released_snapshots_<rollout>.pdf` (`final_figures.released_snapshots`), in
  `reports/final_acl.tex` Appendix B (retitled "Released Checkpoints: TFNO's Forward Pass and Example Rollouts"), with a
  paragraph and a pointer from Section 2. Report 30 pages, clean build.
* Owner question (2026-12-01): at Ra 1e10 the released CNextU-Net's one-step error map looks worse than the released
  TFNO's. It is not: its error is below half of TFNO's at every percentile 1–99 (median 0.012 vs 0.032, p90 0.042 vs
  0.107, p99 0.102 vs 0.233; pixels above 0.10: 1.0% vs 11.6%). The linear range (to 0.33, set by persistence's and
  TFNO's largest errors) puts 90% of its pixels in the darkest eighth of viridis, where only pixel-scale grain remains;
  persistence's and TFNO's errors are the flow's own one-step change and look like the flow. Owner kept the linear
  scale; the Ra 1e10 caption now explains this.

## 20. Data, model size or training time? A scaling-law reading (Lecture 18; owner, 2026-12-01; no GPU time)

**Question (owner):** is our error capped by the data or by the model size? Answered with Hoffmann et al.'s
L(N, D) = E + A/N^α + B/D^β from existing training logs only. `scripts/scaling_findings.py` (called by `findings.py`)
writes `outputs/findings/scaling/`, `rbbench.scaling` holds the helpers (`tests/test_scaling.py`), and
`final_figures.scaling_law` draws `fig_scaling`. Report: new Section 9 of `reports/final_acl.tex` (`sec:scalinglaw`,
`tab:scalinglaw`, `fig:scalinglaw`), one sentence each in the abstract (finding 3) and the Conclusion, and a new
Section 12 "Future Work" (`sec:future`) holding the runs we had no time for.

**How Eq. (1) was adapted.**
* D in Hoffmann's law counts samples processed, each seen about once. Our budgets are fixed in GPU time, so a 10% and
  a 100% run process the same number of samples (within 1%). The fraction changes only how often the U unique windows
  repeat. Muennighoff et al. 2023: D' = U + U·R*·(1 − e^(−R/R*)), R = D/U − 1; their R* = 15.4 on text. We scan R*.
* N is ~18.6M for every model, so the fit gives E_m = E + A/N^α.
* E from the solver: the Dedalus restart at 512 × 128 reproduces step 1 to VRMSE 1.9e-4 (Ra 1e6) and 6.9e-4 (Ra 1e8).
  That is 1.7% / 2.4% of CNextU-Net 100% / 4 h, and 3e-4 / 6e-4 of the loss in MSE. So E ≈ 0 and E_m ≈ A/N^α.
  Ra 1e10 is not usable (our time step, D25).
* Loss: the validation loss logged at the end of each run (normalised MSE on the 64 validation windows; MSE ≈
  VRMSE², so −10% loss ≈ −5% VRMSE). Training loss: mean of the batch losses logged over the last 10% of the budget.
* Only annealed endpoints: the 4 h core runs, the dedicated 1 h runs at 10% (`train_1h`) and CNextU-Net 1 h at 100%
  (`train_1h_f100`), and the learning-rate search's 20-min runs at 1e-3 (seed 0, 512 validation windows). That gives
  5 / 4 / 4 configurations for CNextU-Net / TFNO / AViT as released. The corrected AViT has 2 (not fitted).
* Side finding: in validation loss the 4 h runs' unannealed 1 h checkpoints are *not* worse than the dedicated 1 h
  runs (CNextU-Net 0.0071 vs 0.0081 at 10%; TFNO 0.0171 vs 0.0198; AViT 0.0102 vs 0.0103). The 1 h checkpoints'
  known deficit (D6) is in VRMSE, which onset dominates.

**Direct tests (no fit), validation loss:**

| Model | 10× data, same budget | More training, same data | val / train at 4 h, 10% / 100% | Floor E_m / L(100%, 4 h) | Capped by |
|---|---|---|---|---|---|
| CNextU-Net | −7.7% (4 h), −1.6% (1 h) | 20 min→1 h −50% (×3); 1 h→4 h −50% (10%), −53% (100%) | 1.47 / 1.21 | 33–41% (R* ≥ 50) | training time |
| TFNO | −4.8% | −29% (×3), −27% (×4) | 1.13 / 1.06 | 50–68% (R* ≥ 50) | capacity, then training time |
| AViT (corrected) | −12% (seed spread at 10%: 10%) | 1 h checkpoint→4 h −33% / −45% | 1.45 / 1.16 | not fitted | training time, mild data limit at 10% |
| AViT as released | −33% | −19% (×3), −3% (×4, 10%); checkpoint at 100% −24% | 3.14 / 1.31 | 3–100% (R* 8–30) | data, at 10% |

**Reading.**
* CNextU-Net: every 3–4× of training halves the loss; 10× data gives 2–8%. At 100% it makes 2.8 passes, so D' ≈ D.
  The best fit (R* = 100) predicts fresh data at the same budget −0.3% and 16 h at 100% −40% (0.00226 vs 0.00380).
  The released CNextU-Net (same size and data, longer training) bounds the floor at ≤ (0.0382/0.0489)² ≈ 0.61 of our
  loss, which agrees with the fit.
* TFNO: training loss 4.2–4.5× CNextU-Net's and within 6–13% of its validation loss, so it cannot fit even the
  windows it has seen. Its floor is half to two thirds of its loss, consistent with the Fourier truncation (|k_x| ≤
  12.6; 87–95% of the true one-step change lies above it, section 3). The fit gives −21% for 4× training.
* AViT as released memorises the 10% subset (175 passes; training loss halves from 1 h to 4 h while validation moves
  3%). This is where its −16.5% "data effect" in developed VRMSE came from. Corrected, it behaves like CNextU-Net.
* β: 0.71 (CNextU-Net) and 0.44–0.60 (TFNO), against 0.095 for language data (Kaplan): our D axis is early training,
  so the models sit on the steep part of the curve.

**Caveats.**
* The floor depends on R*. With R* = 15.4, CNextU-Net's fit misses by 9% rms (log), against 3% seed noise. Only
  R* ≥ 50 fits, so repeated windows keep their value longer than repeated text.
* Without the 20-min points (another validation sample) no floor is constrained (0–100%; `floor_without_20m.csv`).
  The direct tests do not need them.
* One model size: A and α cannot be separated. The learning rate is not re-tuned per budget (Porian et al. 2024).
  One-step loss only.

**Future work (in the report, Section 12; not run, no time; ~40 SU per paid GPU-hour):**
* Model size: CNextU-Net and the corrected AViT at half and a quarter of the width (≈ ¼ and 1/16 of the parameters,
  4.6M / 1.2M). One seed, 1 h, 10% and 100%: 8 runs, ~12 GPU-h. A larger CNextU-Net does not fit batch 64 in fp32
  (58.7 GB now).
* TFNO with about 2× the modes per direction (e.g. 32 × 17), 100%, 1 h and 4 h: ~7 GPU-h.
* 30% data at 4 h for the three families (the nested subset is committed): ~15 GPU-h.
* CNextU-Net 16 h at 100%, to test the predicted −40%: ~18 GPU-h.
* Total ~35 GPU-h (~1,400 SU) without the 16 h run, ~53 (~2,100 SU) with it.
* Also: per-size learning-rate search, fits to rollout scores, and solver grids as low-fidelity training data.

Report: `reports/final_acl.tex` builds clean, 33 pages (was 30; the new section adds 2.5 pages). New references:
Kaplan 2020, Hoffmann 2022, Muennighoff 2023, Porian 2024 (arXiv pages checked 2026-12-01). 246 tests pass.

## 21. `reports/` reorganised (owner, 2026-12-01)

* The abstract and the mid-project report moved to `reports/earlier_submissions/`, with git history kept (`git mv`):
  * `abstract.tex`;
  * `midproject.tex` and its untracked log;
  * the submitted check-in PDF `project_check_in.pdf`;
  * the mid-project figures (`figures/fig_*`, 26 files).
* `reports/` now holds the final report only: `final_acl.tex` / `.bib` / `.pdf`, `acl.sty`, `acl_natbib.bst`,
  `figures/final/`, `sync_figures.sh` and `deprecated/`.
* The final report used three mid-project figures (`fig_system`, `fig_loader`, `fig_released_by_window`).
  `scripts/final_figures.py` now also draws them into `figures/final/`, with the same functions; they are
  pixel-identical to the mid-project copies.
* `final_acl.tex` now looks only in `figures/final/`.
* `scripts/report_figures.py` writes to `reports/earlier_submissions/figures/`.
* `.gitignore` covers LaTeX by-products in subfolders (`reports/**/*.log` and so on).
* Checked:
  * `final_acl.tex` builds, 33 pages, no "pending" boxes or undefined references;
  * `earlier_submissions/midproject.tex` builds, 20 pages;
  * `abstract.tex` builds.
* Dated notes above that name the old paths (`reports/midproject.tex`, `reports/figures/`) describe the layout at the
  time.

## 22. Final report shortened: main body 22 → 16 pages (owner, 2026-12-01)

* Owner: the main text was too long; move material to appendices, keep every figure and table, keep the flow and the
  methods readable. Nothing was deleted except repetitions; every number cut from the main text now sits in an
  appendix. Backup of the previous source and PDF: the session scratchpad (`final_acl_before_shortening.*`).
* Main-body prose 8,179 → 5,399 words (−34%); appendix prose 2,724 → 5,426. Main body plus references now end on
  page 16 (were 22); 34 pages in all (were 33), clean build (no overfull lines or undefined references).
* Structure: the old Section 3 "Training Setup and Budgets" is folded into Section 1's Training paragraph (search,
  batch/precision and data-copy details to Appendix J, Recipe), so the main body has 11 sections. Three new appendices:
  G "Numerical-Solver Details", H "Uncertainty Quantification Details", I "Scaling-Law Details".
* Floats moved to appendices: `tab:headline` (Metric details), `fig:curves` (Recipe), `tab:compute` and `fig:time`
  (Resource accounting), `tab:conformal`, `tab:uqcond`, `fig:uqrel` (UQ details). `tab:resources` stays in Section 4.
* Repetitions removed: the 1 h → 4 h gains (were stated three times; now once, in "Ten times more data"), the two code
  errors (Models paragraph only; the model-table caption is one sentence), the solver motivation (Section 5 only), the
  ensemble's "30% narrower" intervals (once per place), the overlapping model-size items of Future Work (merged).
* Moved text: field-wise numbers, spectra numbers, error-by-Ra numbers, 1 h rollouts, Nusselt details and 1 h
  Nusselt (Appendix F); solver cost ratios, 10% and released matches, AViT match details and the Ra = 1e10 time-step
  limitation (G); per-field CRPS, PIT, wall rows, per-Ra variance, seed-pair details and the reliability/window-coverage
  paragraph (H); effective-data derivation, E ≈ 0 from the solver, runs used, the released-model bound, exponents, full
  caveats and the CNextU-Net memory limit for larger sizes (I); initial condition, x grid and subset sizes (A); t_on by
  Rayleigh number and the frame-50 check (D).
* Dropped (planning detail only): Future Work's totals (35 / 53 GPU-hours for the scaling-law items).
* A `\clearpage` before Appendix J keeps the UQ and scaling floats next to their appendices (without it they trailed by
  up to three pages; same page count).

### 22a. Uncertainty quantification moved to the appendix (owner, 2026-12-01)

* Abstract: finding (6) "Conformal intervals scaled by an ensemble's spread stay calibrated through 30-step rollouts"
  removed, "and how far its forecasts can be trusted" dropped from the opening sentence, and (7) renumbered (6).
* The main-text Section "Uncertainty Quantification" (former §7) merged with Appendix H into one Appendix H
  "Uncertainty Quantification" (`app:uq`): motivation, methods (with the former "Further measures"), `tab:uqa`, the
  ensemble (main paragraph and details), seed pairs and conformal intervals (main paragraph, details, `tab:conformal`),
  shifts with `fig:uq`, then reliability and coverage window by window with `tab:uqcond` and `fig:uqrel`. The short
  "Coverage beyond the average" paragraph was dropped as a duplicate of the reliability paragraph; no number lost.
* Main-text pointers to Appendix H: Section 1's metrics paragraph, the choice table's "Calibrated uncertainty" row,
  negative result (e) and the Conclusion's last sentence. The correlation appendix's reference now says Appendix H.
* Sections renumbered: scaling law 7, Findings 8, Conclusion 9, Future Work 10. Main text ends on page 14, references
  on 15; 34 pages in all, no undefined references, overfull lines or underfull vboxes.
* Section 1 "Additional measures" rewritten as six short items in the style of (a) and (b): spectrum, Nusselt, failure
  horizon, pattern correlation, inference time and memory, uncertainty (with the spread-scaled conformal result, owner).
  The duplicate "(e)" and the repeated Appendix H pointer were removed. The failure-horizon explanation (threshold 1 =
  spatial mean, a displaced but realistic flow ≈ √2, so 2 and 5 mark amplitude errors and breakdown; right-censoring and
  Kaplan–Meier) moved to a new "Failure horizon" paragraph in Appendix D.
* Build engine (owner works in Overleaf, 2026-12-01): Overleaf compiles with pdfLaTeX, while the local builds so far
  used `tectonic` (XeTeX), whose line and page breaks differ (34 pages vs 33). pdfLaTeX is now installed locally as
  TinyTeX in `~/Library/TinyTeX` (no PATH change; packages added with `tlmgr`: booktabs, caption, lineno, microtype,
  sttools, xurl, psnfss, times, ec, courier). Build to match Overleaf:
  `export PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$PATH"; cd reports; pdflatex final_acl; bibtex final_acl;
  pdflatex final_acl; pdflatex final_acl`. With pdfLaTeX: 33 pages, main text through page 13, Appendix A on page 15;
  Fig. 5 (rollouts) placed at the top of page 7 by moving its source after the Rollouts paragraph.
* Pattern correlation removed from the final report (owner, 2026-12-01): Appendix E "Pattern Correlation Along
  Rollouts" (text, `tab:corr`, `fig:corr`) deleted; main-text item (d) in "Additional measures" and the closing sentence
  of the Rollouts paragraph removed; the "Correlation at step 30" row of the AViT as-released vs corrected table
  (Appendix C) removed, since the metric is no longer defined. The results stay in section 14 of these notes and in
  `outputs/findings/uq/uq_correlation{,_time}.csv`; `fig_correlation.pdf` remains in `reports/figures/final/`, unused.
  Appendices are now A–K. pdfLaTeX: 32 pages.
* Rollouts paragraph (Section 3) rewritten as four short paragraphs (owner): why rollouts differ; after four hours;
  after one hour; other views (onset, paper protocol). Same numbers.
* "Field-wise error" and "Physical fidelity" (spectra) moved from Section 3 to Appendix E (owner), each merged with the
  appendix paragraph on the same topic (their table and figure were already there). The scaling appendix's pointer to
  the spectra now names Appendix E. pdfLaTeX: 32 pages.
* "Error by Rayleigh number" and "Heat transport" moved from Section 3 to Appendix E with `fig:rayleigh` and
  `tab:nusselt` (owner), each merged with the appendix paragraph on the same topic; repeated numbers (released
  CNextU-Net's drift, the truth's own 15% variation) stated once. Section 1's Nusselt item now points to Appendix E.
  pdfLaTeX: 32 pages; main text through page 13, Appendix A on page 14.
* Solver baseline against all three families (owner, 2026-12-01). The matching rule (D29) is unchanged, but it is now
  applied to AViT (corrected), CNextU-Net and TFNO at both fractions, with AViT as the main reference
  (`findings_figures.solver_matching`, `final_figures.solver`; figure lines for all three, ratio panel against AViT).
  100%, four hours, matching grid / break-even:
  * Ra 1e6: AViT 128x32 / ~73,000; CNextU-Net 128x32 / ~86,000; TFNO 64x16 / never (the grid costs less per forecast
    than TFNO).
  * Ra 1e8: AViT 512x128 / ~1,500; CNextU-Net 256x64 / ~6,200; TFNO 128x32 / ~47,000.
  * Ra 1e10: none for any model (our time step). At 10%, TFNO at 1e10 is matched by 384x96 (~1,900).
  Training cost per 100% run, from sacct: AViT 206, CNextU-Net 185, TFNO 231 SU.
  Fix: `scripts/findings.py` counted a job twice when a run restarted inside it (TFNO 100% s0: 349 instead of 231 SU
  per run); it now counts each billed task once. CNextU-Net's numbers are unchanged.
  Report: Section 5 text, Table 6 (9 rows, regime sub-headings), Fig. 8, Appendix F, the choice-table row and the
  Conclusion updated. pdfLaTeX: 32 pages.
* Fig. 8 (solver) redrawn as a 2 x 2 grid (owner: the four panels in one row were squeezed): Ra 1e6 and 1e8 on top,
  Ra 1e10 and the cost panel below, legend in two rows; caption updated. The `\clearpage` before Appendix I
  (Recipe) was removed: with the taller figure it left page 28 74% blank, and without it the floats still sit within
  a page of their text. pdfLaTeX: 32 pages.
* Solver section simplified to AViT only (owner: table and figure too crowded). Table 6 and Fig. 8 show AViT (plus
  the released CNextU-Net and persistence in the figure); the text says why: a grid that matches AViT also matches the
  less accurate CNextU-Net and TFNO (checked at Ra 1e6 and 1e8), so AViT is the hardest test. CNextU-Net's and TFNO's
  matches and break-evens moved to Appendix F ("Further comparisons"). `findings.py` still computes all of them.
* Uncertainty quantification dropped from the final report (owner, 2026-12-01: "we won't include this in our study").
  Removed: Appendix G (text, `tab:uqa`, `tab:conformal`, `tab:uqcond`, `fig:uq`, `fig:uqrel`), Section 1 item (d),
  the choice-table row, negative result (e), the Conclusion's sentence, the "Uncertainty measures" paragraph of the
  metric appendix, and the beta-NLL / ensemble notes in the recipe table. The compute table keeps every job so the
  totals still add up: the ensemble's training is "Runs for an analysis not included in this report (ten 1 h runs)",
  its evaluation jobs "Noise-robustness evaluation" (they also produced the noise results), the 1 h MSE runs "Dedicated
  1 h runs (used in the scaling-law reading)". Code, outputs (`outputs/findings/uq/`) and section 14 of these notes
  stay. Appendices now A–J; pdfLaTeX 29 pages. Backup of the source before the removal: scratchpad
  `final_acl_before_uq_removal.tex`.
* Future Work gains a closing paragraph on two further evaluations (owner): pattern correlation (double penalty,
  Gilleland et al.) and uncertainty (deep ensemble, split-conformal intervals), stated as directions without the
  results that were left out. pdfLaTeX: 29 pages.
* Cover page and table of contents added to `reports/final_acl.tex` (owner). Cover (`titlepage`, one column): course,
  title and subtitle between rules, `fig_system` with a one-line caption, author, "Final Report", December 2026, and
  the repository URL. Contents (one column): Sections 1–10, References, then "Appendices" A–J, bold entries with dot
  leaders, black links. Both pages are unnumbered (`\pagenumbering{gobble}`); numbering restarts at 1 on the paper's
  first page, so every page number quoted earlier still holds. acl.sty disables `\addcontentsline`, but hyperref,
  loaded after it, restores it, so `\tableofcontents` works; References get an entry through `\addcontentsline` before
  `\bibliography`. pdfLaTeX: 31 pages (2 front + 29). Backup: scratchpad `final_acl_before_cover.tex`.
* Cover page made plain (owner: "too fancy"): no figure, rules or link; title and subtitle, author, then course,
  "Final Report" and the date, centred on the page. pdfLaTeX: 31 pages.
* UCI logo added at the top of the cover (owner), 3.5 cm high, from the image the owner supplied, cropped to its
  edges and saved as `reports/figures/uci_logo.png` (upload it to Overleaf at the same path).
* Conclusion merged into Section 8, retitled "Findings and Conclusions" (owner: the Conclusion repeated earlier
  sections). Kept from it: the one-line takeaway (architecture and correct code matter more than ten times the data),
  "TFNO ... but the least accurate", and the scaling-law verdict (training time caps CNextU-Net and AViT, TFNO near a
  capacity limit). Dropped as repetition: the model ranking, AViT as released, onset vs persistence, the solver
  break-even. Future Work is now Section 9. pdfLaTeX: 31 pages.
* Page 1 title block removed (owner: the cover already has title and author): `\maketitle` replaced by `\twocolumn`.
* Appendix C (AViT's attention) rewritten for readers without the technical background (owner), under run-in headings:
  how AViT is meant to work (patches, axial attention: column then row), what The Well's code does instead (the
  horizontal step points at the attention heads, so each 16-pixel strip is predicted from itself), what this does to
  the predictions (seams, explained before the numbers), and the fix. Same facts and numbers; tables, figure and "What
  the correction changes" unchanged. pdfLaTeX: 31 pages. Backup: scratchpad `final_acl_before_avit_rewrite.tex`.
* Appendix C shortened (owner: too long): four short paragraphs (how AViT should work, the error, effect on the
  predictions, the fix). Dropped details: the perturbation check, the edge/centre error ratio (still in the table),
  the GroupNorm link, the report date of the issue. pdfLaTeX: 30 pages.
* Appendix C: the seam measurement sentence and its table (`tab:avitseams`) removed (owner); the text now only says the
  predictions show vertical seams (Fig. b). The seam numbers stay in section 17 of these notes.
* Section 1 "Additional measures" made explanatory (owner): an opening sentence (VRMSE is one number per forecast) and,
  for each measure, why it is reported: spectrum (which scales are wrong), Nusselt (a physical quantity, the main one
  in convection), failure horizon (rollouts that blow up), inference cost (decides network vs solver), and noise
  (imperfect initial states). pdfLaTeX: 30 pages.
* Section 1 "Additional measures" now lists every measure in the report with its link and purpose (owner): in the main
  text (a) failure horizon, (b) flow snapshots, (c) inference time and memory; in Appendix F (d) field-wise error,
  (e) error by Rayleigh number, (f) error around each trajectory's onset, (g) kinetic-energy spectrum, (h) heat
  transport; then the three separate studies (noise, solver, scaling law), training curves (Appendix E) and metric
  definitions (Appendix D). Appendix letters come from labels (the owner moved the recipe appendix to E).
  pdfLaTeX: 30 pages.
* Appendix F restructured as "Additional Measures" (owner): one subsection per measure, in the order Section 1 lists
  them, each with "What and why" (definition and purpose) and "Results", followed by its float: F.1 failure horizon
  (new write-up: thresholds 1/2/5, the sqrt(2) displaced-flow case, censoring and Kaplan-Meier, four-hour and one-hour
  results from Table 4, incl. the former "Rollouts after one hour"), F.2 error per field, F.3 error by Rayleigh number,
  F.4 error around each trajectory's onset, F.5 kinetic-energy spectrum, F.6 heat transport, F.7 flow at Ra 1e10. The
  spectrum, Nusselt and end-of-onset definitions moved from Appendix D into their subsections. Section 1's list now has
  (a) snapshots and (b) inference cost in the main text, (c)-(h) pointing to F.1-F.6. Pointers updated (TFNO one-hour
  instability -> F.1; scaling appendix -> F.5). The contents page lists the subsections. pdfLaTeX: 30 pages. Backup:
  scratchpad `final_acl_before_measures_appendix.tex`.
* Section 3 opening and "One-step test error" rewritten as flowing prose (owner: too terse, not introduced): the
  intro says what the section asks and in which order it answers it (one step, more data, rollouts, the predicted
  flow); the one-step part is three short paragraphs (what is tested and how to read it; the four-hour ranking and
  time vs data; onset and seeds) instead of numbered points. Same numbers. pdfLaTeX: 31 pages.
* Section 4: new paragraph "Why the 100% runs held less time" after "Cost to train" (owner): the 10% runs read from the
  shared file system (~98 samples/s, stalls of 5-22 min; TFNO needs 116/s, so 2.5-2.8 h of data waits per run,
  CNextU-Net 0.8-1.1 h); before the 100% runs each job copied the training split (294 GB) to the node's disk in 3-10
  min, cutting waits to at most 0.1 h; the compute-time budget kept the results comparable; the rest is checkpoint
  writes to the shared file system.
* Section 4 "Why the 100% runs held less time" shortened to four sentences (owner); the exact waits and rates stay in
  the resource-accounting appendix.
* Table 5 (cost): the two footnote marks on AViT's row removed (owner: confusing); the caption now says in words that
  AViT's 10% runs read from the node's disk and that its batch-64 time was measured before the attention correction,
  which does not change the computation.
* Section 5: "so the model's error there is model error, not chaos" replaced by an explicit sentence (owner asked what
  it meant): the solver stays close to the truth for 30 steps at Ra 1e6, so the flow is predictable there and AViT's
  error comes from the model, not from the chaotic growth of small differences.
* Section 5 results rewritten per Rayleigh number (owner): a lead-in on what is compared (accuracy, then wall time and
  SU equivalents per 30-step forecast) and one short paragraph per regime with the accuracy ratio at steps 1/10/30 and
  the cost ratio. New in the text: at Ra 1e10 even the full 512x128 grid (1,278 s, ~7,500x AViT's wall time) is
  1.2-1.8x less accurate than AViT at every step (0.658 vs 0.557 at step 30), with the time-step caveat. Ratios from
  `outputs/findings/solver_comparison.csv`.
* Section 7 "How the formula applies here" rewritten in plain steps (owner: overcomplicated): fixed model size makes
  A/N^alpha a constant; the GPU-time budget makes 10% and 100% runs see the same number of samples, so the data
  fraction only changes repetition; D' discounts repeats; the formula becomes L = E_m + B/D'^beta; the solver gives
  E ~ 0, so E_m is the capacity limit. "No GPU time was used" dropped.
* Choice table (Table 9) moved from page 13 to the bottom of page 12, under Section 8's text (owner): its source now
  sits just before `\section{Findings and Conclusions}` with `[b]`; "Limitations and Future Work" now starts page 13,
  and Table 8 (scaling law) moved up to page 11 beside Fig. 10. pdfLaTeX: 31 pages.
* Compute table (`tab:compute`) moved to directly below the issues appendix's opening sentence (owner). It is now a
  fixed, non-floating table (`minipage` + `\captionof`), since as a float it had to follow the table* before it and
  landed alone on a page. Rows shortened to one line each (labels condensed, same numbers) and the caption shortened,
  so it fits on page 26 under the sentence. The time-per-run table's source now follows it, so tables still number in
  page order (compute 18, time 19, issues 20). pdfLaTeX: 30 pages.
* Data-loader figure (`fig:loader`) moved to just before "Encountered Issues", single column, as a fixed figure under
  the compute table (owner). To fit it on page 26, the Resource Accounting paragraphs were shortened ("Compute for the
  whole project", "Timer", "Storage"; same facts: 83.3 GPU-h for the core runs as first trained = 81.1 paid + 2.2
  free). The GPU-time figure's source now follows the loader figure, so figures number in page order (loader 20,
  GPU time 21). pdfLaTeX: 30 pages. Backup: scratchpad `final_acl_before_loader_move.tex`.
* Section 9 "Limitations and Future Work" cleaned (owner): each limitation stated once; limitation (i) loses its
  self-reference; "Future work" now has an intro saying the first three items address limitations (h) and (i), and
  the items (model size, TFNO's modes, third fraction and longer training, other directions) no longer restate them.
  The solver-data and two evaluation ideas are grouped under "Other directions". No point removed. pdfLaTeX: 30 pages.
* Section 7 (scaling-law reading) prose shortened by about a fifth (owner; 624 -> 509 words outside floats): the intro
  folds the question into one sentence, "How the formula applies here" states the two simplifications directly, the
  three direct tests are one sentence, and the per-model paragraphs and caveats are tighter. Every number, the
  equation and the floats are unchanged; dropped only repetitions ("model size and data accounts for almost none",
  "buoyancy and vertical velocity" for the snapshot cutoff). pdfLaTeX: 30 pages.
* AViT as released removed from Section 7 (owner: it is bugged): its row in Table 8, the sentence on it memorising the
  10% subset, and its points in Fig. 10 (`final_figures.SCALING_MODELS`; figure redrawn). Appendix H (scaling details)
  still mentions it.
* Appendices made concise (owner: less text, mostly tables and figures): prose cut from 4,980 to 2,844 words
  (A 199->141, B 326->246, C 351->285, D 1,719->796, E 498->297, F 408->259, G 377->187, H 847->378; I and J
  unchanged). Every table and figure kept, in the same order. Dropped: numbers already in the tables (failure-horizon
  persistence and one-hour 10% values, field-wise 30-step values, per-Ra detail values, log spectral errors,
  one-hour Nusselt per-model detail), the kappa/nu data units and wall check (A), the "Why the two phases" paragraph
  (merged into the VRMSE paragraph, Table 9 kept, F), wall-time ratios and 64x16 divergences (G), and all remaining
  AViT-as-released discussion in the scaling appendix (H). pdfLaTeX: 27 pages (main text unchanged, through page 13).
  Backup: scratchpad `final_acl_before_appendix_trim2.tex`.
* Main body shortened further (owner, 2026-12-03; the professor found it long): the "Numerical-Solver Baseline"
  section moved to Appendix G (now titled "Numerical-Solver Baseline", merged with the former solver details: intro,
  Table 17, Fig. 19, results per Ra, other models, the Ra = 1e10 time-step limitation), and "Robustness to Input
  Noise" became Appendix D.7 of Additional Measures (Table 12, Fig. 16; text unchanged). Main-body pointers updated:
  Data and Methods (solver sentence; noise is now item (i) of the additional measures; the solver and scaling-law
  reading "complete the comparison"), Table 3 caption, the scaling-law floor (E ~ 0), the choice table rows (noise,
  many forecasts), Limitations (e) and Future work now point to the appendices; so does the issues table. Abstract
  unchanged. Main sections now 1-7; main text ends on page 11 (was 13); 27 pages in all, no overfull lines or
  undefined references (pdfLaTeX). Backup: scratchpad `final_acl_before_solver_noise_move.tex`.
* Section 1 renamed "System and Methodology", and the former Section 2 "Pipeline Validated Against the Released
  Checkpoints" folded into it as the run-in paragraph "Pipeline check against the released checkpoints" (owner,
  2026-12-03); text, Table 2 and Fig. 2 unchanged. Main sections now 1-6 (System and Methodology; Accuracy; Cost;
  Scaling law; Findings and Conclusions; Limitations and Future Work). 27 pages, clean pdfLaTeX build. Backup:
  scratchpad `final_acl_before_pipeline_merge.tex`.
* Main-body sections regrouped (owner, 2026-12-03): Section 1 split into "1 Introduction" (Task, moved first;
  Physical system; Data) and "2 Methodology" (Models, Training, Reference and baseline, VRMSE, Onset, Additional
  measures, Pipeline check; keeps label sec:setup); "3 Experiments and Results" holds the former accuracy, cost and
  scaling-law sections as subsections 3.1-3.3 (labels unchanged); "Findings and Conclusions" renamed "4 Discussion and
  Conclusion"; "5 Limitations and Future Work". No text changed except "This section" -> "This subsection" in 3.1.
  27 pages, clean pdfLaTeX build. Backup: scratchpad `final_acl_before_section_regroup.tex`.
* `fig_test_by_window` (Fig. 3) is now one panel, our 100% models only (owner, 2026-12-03): `final_figures.test_by_window`
  takes `fraction=1.0`; the caption says the 10% models follow the same curves, slightly higher (Table 3), and the
  text says the figure shows the 100% models. Page layout unchanged (27 pages, clean pdfLaTeX build).
* The pipeline check moved from the end of "Data and Methodology" to the start of "Experiments and Results" as
  subsection 3.1 "Pipeline Check Against the Released Checkpoints" (label sec:pipeline), with Table 2 and Fig. 2;
  the accuracy, cost and scaling-law subsections are now 3.2-3.4 (owner, 2026-12-03). 27 pages, clean build.
* Table 2 and Fig. 2 (pipeline check) moved from the top of page 4 to the bottom of page 3 (owner, 2026-12-03): one
  `figure*[b]` holding both, each with its own `\captionof` (table / figure) so the numbers stay Table 2 and Fig. 2;
  source placed before "Onset and developed convection." 27 pages, clean build.
* Scaling-law reading moved from main-text subsection 3.4 to Appendix H, "Scaling-Law Reading for Data and Training
  Time" (owner, 2026-12-03), merged with the former "Scaling-Law Details": formula, how it applies, Fig. 19, Table 17,
  the three direct tests and per-model findings, then effective data size, the floor E, points, further results and
  the detailed caveats (the short main-text caveats were dropped as repeated). Main-body pointers (Methodology,
  data-scaling paragraph, Discussion, Future work and its Eq. reference) now cite Appendix H. Main text ends on page 9;
  27 pages, clean pdfLaTeX build. Backup: scratchpad `final_acl_before_scaling_move.tex`.
* Appendix reordered (owner, 2026-12-03): A Physical system; B "Errors in The Well's Code" (new, label app:upstream,
  two-sentence intro) with B.1 the released-checkpoints/TFNO section and B.2 the AViT-attention section (labels
  app:tfno, app:avit kept); C Detailed Training Recipe; D Metric Details; E "The Models Seen from Different Angles"
  (was "Additional Measures", label app:results; new intro saying each subsection shows which model is better from
  which angle); F Solver; G Scaling law; H Resource Accounting; I Encountered Issues. Methodology's additional-measures
  sentence now points to Appendix E. 27 pages, clean pdfLaTeX build. Backup: scratchpad
  `final_acl_before_appendix_reorder.tex`.
* Appendix E.8 "Flow at the Highest Rayleigh Number" and its figure (Ra = 1e10 snapshots) removed (owner,
  2026-12-03), with the main-text pointer in "What the predictions look like", the mention in Appendix E's intro and
  the cross-reference in the released-checkpoint Ra = 1e10 figure caption. 27 pages, clean pdfLaTeX build. Backup:
  scratchpad `final_acl_before_snap10_removal.tex`.
* Abstract gains finding (4): the models were compared on further properties (rollout stability, error by field and
  Ra, spectrum, heat transport, noise, cost, solver) to show which is preferable from which perspective, summarised in
  the choice table (owner, 2026-12-03).
* Cost subsection ("Cost Comparison", was 3.3) moved to Appendix E.8 "Cost to Train and to Use" (label app:cost,
  was sec:cost), with Table 15 and Fig. 16 and the whole-project compute sentence (owner, 2026-12-03). Methodology's
  measures list: inference time and memory are no longer a main-text item; the appendix items are re-lettered (b)-(h)
  and (i) is now the cost to train and to use; Appendix E's intro and the Training paragraph's pointer updated. Main
  text ends on page 8; 27 pages, clean pdfLaTeX build. Backup: scratchpad `final_acl_before_cost_move.tex`.
* New main-text subsection 3.3 "Findings from the Additional Measures" (label sec:measures; owner, 2026-12-03): the
  significant comparisons from Appendix E.1-E.8 in four short paragraphs: AViT (rollout stability 92-96% below
  VRMSE 1, closest spectrum and heat transport 5-7%, cheapest batched forecasts, a seventh of the memory); CNextU-Net
  (most robust to noise x1.47, last in heat transport); TFNO (fastest single forecast, too smooth from k_x ~ 25); common
  to all (buoyancy hardest, onset deficit from velocity, beat persistence ~20 frames before onset, Ra 1e6 -> 1e10 error
  x5-13 and AViT's lead 1.6x -> 5-7%). Points to Table 5. 27 pages; one 0.8 pt overfull vbox on a float page
  (invisible). Backup: scratchpad `final_acl_before_measures_summary.tex`.
* Section 3.3 gains two short paragraphs (owner, 2026-12-03): "Against a numerical solver" (128x32 matches AViT at
  Ra 1e6 at about 3x its cost per forecast; at 1e8 only the full grid, training pays off after ~1,500 forecasts; at
  1e10 none, limited by our time step; a network is worth training mainly when many forecasts of turbulent flow are
  needed) and "What limits each model" (training time caps CNextU-Net and AViT: 1 -> 4 h lowers validation loss by a
  third to a half, 10x data by 2-12%; TFNO closest to a capacity limit, Fourier truncation). The intro now names
  Appendices E, F and G. 27 pages, clean pdfLaTeX build.
* Section "Results and Discussion" (former Section 4) removed and merged into Section 3 (owner, 2026-12-03): its
  conclusion became the closing paragraph "Overall." of 3.3 (architecture and code correctness matter more than 10x
  data; AViT leads, CNextU-Net second and most robust to noise, TFNO fastest single forecast but least accurate;
  pointer to Table 5). The scaling-law sentence was dropped as repeated in "What limits each model"; the owner's
  commented-out "Negative results" block is kept in the source. Table 5 unchanged. Main sections now 1-4 (Limitations
  and Future Work is 4). 27 pages, clean pdfLaTeX build. Backup: scratchpad `final_acl_before_discussion_merge.tex`.
* Section 3.3 cut to one paragraph that points to Table 5 (owner, 2026-12-03: the text overlapped the table): the
  families serve different purposes (AViT accuracy/stability/physics/batched cost, CNextU-Net noise robustness, TFNO
  fastest single forecast), low pointwise error does not guarantee the physics, architecture and code correctness
  matter more than 10x data. Table 5 now carries the findings: new rows "Accuracy on every field" (E.2), "Strongly
  turbulent flow" (E.3) and "Right energy across scales" (E.5); the data row adds the scaling-law reading (G); rows
  cite their appendix (E.1, E.4, E.6, E.8, B.2). 27 pages, clean pdfLaTeX build. Backup: scratchpad
  `final_acl_before_measures_trim.tex`.
* Table 5 gains two cost rows from Appendix E.8 (owner, 2026-12-03): "Shortest GPU time per training run"
  (CNextU-Net 4.4-4.6 h at 100%; TFNO 5.5-5.8 h, AViT 5.0-5.2 h; 10% runs from the shared file system 5.2-7.1 h, so
  where the data sit costs more than how much) and "Cheap forecasts with any model" (all three: 133-249 ms, < 0.5 GB per
  30-step forecast; AViT second fastest, 168-170 ms). The TFNO speed row cites E.8. 27 pages, clean build.
* 2026-12-03 ~15:42: `reports/final_acl.tex` was saved from the editor with only one line (203 bytes). Restored from
  the scratchpad backup before the cost rows plus the two later edits (cost rows, measures named in 3.3); its PDF text
  was identical to the last good build (15:36). The owner's new closing sentence of 3.3 was taken from the one-line
  file and reapplied. Any other editor changes made between 15:36 and 15:42 are not recoverable from here (VS Code's
  Timeline / local history may have them). The one-line file is kept as scratchpad `final_acl_broken_oneline_1542.tex`.
* Section 3.3 limited to the additional measures (owner): "accuracy" and "least accurate" (main results) replaced by
  rollout stability, physical fidelity (spectrum, heat transport), batched cost, noise robustness and TFNO's smoothness;
  the owner's closing sentence now attributes the architecture/training-time point to the scaling-law reading; a new
  sentence after the paragraph says Table 5 brings together the main findings of 3.2 and the significant findings of
  the additional measures, each row pointing to its appendix. 27 pages, clean pdfLaTeX build.
* Section 3.3 renamed "Summary of Findings" and Table 5 limited to main findings (owner, 2026-12-03). Removed rows:
  cheap forecasts with any model, more training data at the same budget, only one hour of training, convection onset,
  many forecasts at Ra <= 1e8; they are now "Secondary findings" (a)-(e) in 3.3, same numbers. Table order: the two
  main-result rows (accurate and stable: AViT; convolutional alternative: CNextU-Net) first, then the appendix-backed
  rows. 3.3 now opens with what Table 5 holds, then the secondary findings, then "Across the additional measures" (the
  owner's paragraph, unchanged). Table caption unchanged. 27 pages, clean pdfLaTeX build. Backup: scratchpad
  `final_acl_before_table5_split.tex`.
* Section 3.3 "Summary of Findings" rewritten (owner, 2026-12-03): "Main findings (Table 5)" says the first two
  rows come from the main experiments and the rest from the additional measures (Appendix E), then gives the overall
  picture per model and the heat-transport caveat; "Further findings" is a five-item list (training time over data
  with the scaling-law reading; one hour of training; convection onset; cost of use; numerical solver), same numbers
  as before. The separate "Across the additional measures" paragraph was folded into "Main findings". Table 5
  unchanged. 27 pages, clean pdfLaTeX build. Backup: scratchpad `final_acl_before_summary_rewrite.tex`.
* Future work shortened from 446 to 265 words (owner, 2026-12-03); every item kept: model-size sweep (rationale,
  half/quarter size, learning rate re-searched, 65 GPU-h / 2,600 SU or 12 GPU-h reduced), TFNO with twice the modes
  (7 GPU-h), 30% subset (15 GPU-h) and a 16-hour CNextU-Net (18 GPU-h) plus fitting rollout scores, and other
  directions (solver grids as lower-fidelity data, pattern correlation, ensembles with conformal intervals). The
  intro now cites limitations (f) and (g), the owner's current letters for model size and the dropped 30% fraction
  (was "(h) and (i)"). 27 pages, clean build. Backup: scratchpad `final_acl_before_futurework_trim.tex`.

- 2026-12-06: Table 5 (`tab:choice`) of `reports/final_acl.tex` no longer has the "Shortest GPU time per training run" row (owner): all runs train for the same four hours of GPU time, so held time is not a model choice. Held times remain in Appendix E.8 (`tab:compute`).

- 2026-12-06: Appendix G of `reports/final_acl.tex` reduced to the three direct tests (more data, more training, validation/training loss); no effective data D', no fitted floor E_m, no beta or 16-hour prediction (owner). `fig_scaling` redrawn without the fitted curves and floor. The fit code (`rbbench.scaling`, `scripts/scaling_findings.py`) and `outputs/findings/scaling/` stay. Backup: scratchpad `final_acl_before_scaling_simplify.tex`.

- 2026-12-06: Appendix G drops the 20-minute points (owner: unreliable). More-training column is 1 h -> 4 h only: CNextU-Net -50% (10%) / -53% (100%), TFNO -27% (10%), AViT -33% / -45% (one-hour checkpoints). `fig_scaling` redrawn with 1 h and 4 h endpoints only.

- 2026-12-06: `fig_scaling` shows the corrected AViT at 1 h as well, from its four-hour runs' one-hour checkpoints (learning rate ~85% of peak, not annealed): validation loss 0.0052 (10%) / 0.0055 (100%), training loss over the last 10% of the hour 0.0044 / 0.0052. Written by `scaling_findings.checkpoint_points`.

- 2026-12-06: TFNO 100% one-hour point added to `fig_scaling` from its four-hour runs' 1 h checkpoint: validation loss 0.0178, training loss 0.0167; 1 h -> 4 h -23% (Table 17, marked as from checkpoints).

- 2026-12-06: Appendix G no longer shows the Hoffmann scaling-law equation (owner): retitled "What Limits Each Model: Data, Training Time or Capacity"; the three direct tests stand alone, with Kaplan/Hoffmann cited as motivation. Backup: scratchpad `final_acl_before_drop_equation.tex`.

- 2026-12-11: evidence for main-text claims moved into the main text of `reports/final_acl.tex` (owner: claims that
  only pointed to an appendix). New numbers, all 100% data / 4 h, seed means, test set:
  * Developed one-step VRMSE with other onset cuts (kinetic energy at 10% / 25% / 50% of its developed level, frame
    50): AViT 0.0425 / 0.0417 / 0.0405 / 0.0418; CNextU-Net 0.0489 / 0.0480 / 0.0468 / 0.0483; TFNO 0.1074 / 0.1054 /
    0.1025 / 0.1060; released CNextU-Net 0.0382 / 0.0377 / 0.0369 / 0.0382; persistence 0.2292 / 0.2275 / 0.2225 /
    0.2258. At most 4.7% change, same ranking. Onset share of the all-window sum: AViT 66%, CNextU-Net 72%, TFNO 61%,
    released 87%, persistence 16%.
  * Developed one-step VRMSE per Rayleigh number (1e6 ... 1e10): AViT 0.0078 / 0.0125 / 0.0281 / 0.0577 / 0.1025;
    CNextU-Net 0.0131 / 0.0184 / 0.0349 / 0.0650 / 0.1090; TFNO 0.0365 / 0.0607 / 0.0996 / 0.1436 / 0.1892.
    CNextU-Net / AViT: 1.67 -> 1.06 (10% data: 1.57 -> 1.05). Per seed pair at 1e10 the ratio spans 1.02-1.08, so the
    report now quotes the seed means (1.6-1.7 -> 5-6%) instead of "5-7%".
  * Released TFNO (paper-era forward) on test: all 0.300, onset 0.594, developed 0.1933, paper protocol 0.663.
    AViT as released: all 0.112, onset 0.245, developed 0.0636, paper protocol 0.245 (onset and paper protocol
    coincide: 0.2451 and 0.2454); rollouts 5.64 / 0.83 / 0.69, below 1 / 2 / 5: 0.61 / 0.81 / 0.89; Nusselt 25%.
