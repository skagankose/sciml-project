# Instructions for coding agents

The specification is `RB_TheWell_HPC3_Coding_Agent_Implementation_Guide.md`, supplied by the owner. HPC3
conventions follow the owner's "Running Code on UCI HPC3 (Mac for Development)" guide.

Rules:
1. Never start the main sweep (the 12 core runs or any extension runs), request paid Slurm partitions or spend
   lab SUs without explicit owner approval.
2. Never download the dataset to the Mac.
3. Never train from pretrained weights. The Well's released checkpoints may be loaded only to evaluate them as a
   pipeline check.
4. Never tune on the test set.
5. Never edit code on HPC3: change it on the Mac, test, commit, then push.
6. When an upstream API is uncertain, read the pinned source and add a test.
7. Before every push, run `pytest -q` and `python -m rbbench smoke --device cpu --synthetic --grid 64 32 --steps 3 --all-models`.
8. Record every finding (results, cost, run time, training curves, incidents) in `docs/report_notes.md` as it
   happens, for the final report; `scripts/findings.py` regenerates its tables and figures (owner, 2026-11-10).
9. Run every HPC3 job under the class account on the paid `gpu` partition (`-p gpu -A eecs195221_class_gpu`,
   the scripts' default); never `free` or `free-gpu`, CPU work included (owner, 2026-11-21; D31).

## Gates

| Phase | Gate | Status |
|---|---|---|
| A Mac bootstrap | tests + synthetic smoke for all 4 models without data | **passed 2026-10-22** (90 passed, 9 CUDA skipped) |
| B Upstream audit | shapes, parameter counts, random init, gradients; `docs/upstream_audit.md` | **passed 2026-10-22** (Mac CPU; 512×128 forward on CPU) |
| C HPC3 env | `check.sbatch` passes on a real A100; no env/caches in `$HOME` | **passed 2026-11-07** (job 59080323, after the TFNO fp32-only fix; first check 98/99, D8) |
| D Data | 3 splits verified (`rbbench_complete_*.json`); audit physics checks pass | download job 59080236 completed 2026-11-07 (all splits verified by the script). **passed 2026-11-07**: 1400/175/175 trajectories; audit physics checks pass with `physics.y_grid: gauss` (the stored y is a uniform placeholder, D18) |
| D2 Pipeline check | Released CNextU-Net and TFNO through our pipeline score at least as well as published (owner, 2026-11-08) | **passed 2026-11-08** (job 59224204): CNextU-Net 0.234/0.224, TFNO 0.305/0.300 vs published 0.481/0.670, 0.857/0.657; released TFNO with its paper-era forward (D20). In normalised units (the paper's protocol) the published **test** values are reproduced: 0.669 / 0.663 vs 0.670 / 0.657 (found 2026-11-09). The paper's rollouts from frame 0 (Table 3, ">10") are reproduced on test: CNextU-Net 36 / 35, TFNO 142 / 169 over steps 6–12 / 13–30 (job 59407152, 2026-11-09) |
| R Replication | our CNextU-Net and TFNO, trained as long as the paper (24 h on an A100), at least as good as the released checkpoints scored identically (`compare-paper`) | **dropped (owner, 2026-11-21; D29)**. The first attempt (2026-11-08) was I/O-bound and stopped (D23); after the loader fix it was postponed, then dropped with the full-length TFNO (professors' answer 3, D28). The released CNextU-Net is the full-data reference instead, through the study evaluation |
| E Subsets | S10 ⊂ S30 ⊂ S100, no leakage, counts per regime, identical hashes on rerun | **passed 2026-11-23**: real manifests committed 2026-11-07 (nested, no leakage, 4/12/40 per regime). Rerun of the selection from the committed `tasks/split_manifest.json` gives identical ids and `ids_sha256` for all three, and every task manifest points at them by file hash (`tests/test_committed_subsets.py`; the selection needs only the split manifest, no data) |
| F Training engine | real-data mini-run per model on A100; resume and skip; loss decreases | **passed 2026-11-09** on A100 (the learning-rate search): loss decreases for every model, no divergence; runs resumed after `/pub` errors, preemption and a kill during a save |
| G Feasibility | 3 core models (and ConvLSTM if the extension runs): real-data step + 30-step rollout at 512×128 without NaN/OOM; throughput table | **profile 2026-11-08; step times from the search 2026-11-09** (GPU s/step: CNextU-Net 1.19, TFNO 0.55, AViT 0.19; batch 64 fp32, D7). Data waits come from `/pub` stalls, not bandwidth (D24). 30-step rollouts on real data run in the first evaluation |
| H Evaluation | metric tests; deterministic noise; physics self-checks on real data | **passed 2026-11-11** (row 0 and persistence, jobs 59428461/59428462: complete, audit physics check passed, cohort hash matched). Rollout starts frozen 2026-11-10 (D15: `[20, 80, 140]` plus the paper's protocol, owner); cohort `tasks/eval_cohort.json` (175 trajectories, 35 regimes × 5, sha256 0e6dc760…). All 24 core evaluations (12 runs × 1 h / 4 h), the released CNextU-Net and persistence complete by 2026-11-22, every one with the cohort hash and physics audit checked |
| I Sweep | 12-row core manifest (3 models × 10/100% × 2 seeds, 1 h/4 h budgets), A100-only, restart idempotence proven; extensions only with separate approval | **passed 2026-11-22**: all 12 core runs trained their 4 h and were evaluated at 1 h and 4 h on the paid `gpu` partition, class account (10% rows 2026-11-09 to 11-11, after resumes; 100% rows 2026-11-21/22 with the training split copied to node-local disk, `STAGE_DATA=1`). Rates fixed 2026-11-09 (1e-3 for all, D7). Extensions run with owner approval: noise robustness (WP8), uncertainty (WP9), solver baseline (WP6) |
| J Aggregation | one command → tables and figures, missing runs listed | **passed 2026-11-23**: `rbbench aggregate` finds all 24 evaluations (32 with the corrected AViT, 2026-11-25); `scripts/findings.py` and `scripts/final_figures.py` rebuild every table and figure of the final report (`docs/report_notes.md` sections 11–16) |

Nothing is PENDING in `docs/decisions.md`: all three failure thresholds are reported (D16, owner 2026-11-11);
batch size, learning rate, precision, schedule and rollout starts are fixed. The study design follows the final abstract (2026-10-30). Where the code
still differs from it, and which items are deferred, is in `docs/abstract_alignment.md`.

## Progress log

* 2026-10-22: Pinned The Well `e63dec8`, neuraloperator 0.3.0, OpenSTL `eecf8a3` (ConvLSTM cell vendored) and
  torch 2.8.0. Implemented the full package, configs, scripts, Slurm templates and docs. Mac test suite and
  smoke pass on CPU, and all four tiny models also run on MPS. Measured full-size parameter counts:
  18.58M / 19.28M / 14.69M / 13.34M (ConvLSTM effective; 16.74M allocated). Remote dataset sizes confirmed by
  HTTP HEAD. Next: Phase C on HPC3.
* 2026-10-22 (later): Abstract decisions. The 2 h results are checkpoints of the 6 h runs (216 GPU-h of
  training). Normalization uses the shared train-split `stats.yaml`. Models are parameter-matched: AViT
  hidden 384→432 (18.57M), ConvLSTM width 128→152 (18.79M trainable).
* 2026-10-30: Final abstract. The core study is 3 models (CNextU-Net, TFNO, AViT) × 10/100% × 2 seeds = 12
  runs of 4 h each, with checkpoints at 1 h and 4 h, about 100 GPU-h in total. Extensions in priority order:
  noise robustness, a third seed, 30% data, ConvLSTM. Before training, The Well's released CNextU-Net and TFNO
  RB checkpoints are evaluated as a pipeline check (rule 3 amended; checkpoints confirmed on Hugging Face,
  configs match ours). Docs updated to this plan.
  * Code changes still to make: the 12-run sweep defaults, 1 h/4 h budgets, noise off in the core evaluation,
    the released-checkpoint evaluation and GPU-hours accounting.
  * Deferred by the owner: the learning-rate search and downsampling for the backup plan.
* 2026-11-07: Phase C on HPC3. The `well-rb` env built (Python 3.13.18, torch 2.8.0+cu128) after conda's
  downloads into `/pub` kept coming back empty; `setup_env.sh` now keeps conda's package cache on node-local
  disk, and installs run as `setup_cpu.sbatch`. A100 check and the data download submitted. On the Mac:
  * 1 h/4 h budgets, with labels taken from the config everywhere; budget overrides replace the mapping.
  * Core evaluation is clean only; `experiments/noise.yaml` holds the noise extension.
  * `eval-released` (gate D2): released checkpoints pinned by revision and sha256, verified to load into our
    models bitwise-equal to upstream; scored with the same one-step code as our runs.
  * GPU-hours: per-attempt and per-evaluation-pass wall times, summed in `tables/gpu_hours.csv`.
  * `pull.sh --env` no longer also pulls `outputs/`. 100 tests pass; smoke passes.
  * First A100 check (job 59077767): 98 of 99 tests passed, including all four full-size models in fp32 and
    CNextU-Net, AViT and ConvLSTM in bf16. TFNO under bf16 fails in `torch.fft.rfftn` ("Unsupported dtype
    BFloat16"), as The Well's trainer notes. TFNO is now fp32 only: `train` and `profile` refuse bf16 for
    it, and a CUDA test pins the finding (D8). The first download job was preempted after 28 min; it resumes
    on resubmit.
  * After pushing 363bf0a and 78d062f: the second A100 check (job 59080323) passed, so Gate C passed. The
    resubmitted download (job 59080236) completed in 1 h 17 min; the script exits non-zero unless every split
    verifies. Next: dataset audit and subsets (CPU), and the pipeline check (D2) on owner approval.
  * Audit (CPU job): 1400/175/175 trajectories, 40 per regime; subsets 140/420/1400 (4/12/40 per regime)
    written on HPC3. Physics checks failed. The files store a uniform `dimensions/y`, but the README at
    `e63dec8` says "Sampled at Chebyshev nodes along the y axis", and `rayleigh_benard_uniform` differs "only
    by resampling". The wall-value and Nusselt failures follow from applying Chebyshev operators to uniform
    nodes. Added `scripts/probe_y_grid.py` (read-only): stored y, near-wall b rows, and the checks with the
    values on Gauss or Lobatto nodes. On synthetic data with a mislabelled y it identifies Gauss. VRMSE,
    training and the pipeline check do not depend on the y grid; the KE spectrum's y average and Nusselt do.
  * Probe on the real data: the values are on Chebyshev-Gauss nodes. With them, b at the walls is 1/0 within
    6e-10, u is 9e-8 of the rms and the conductive part is 1 within 3e-9; Lobatto fails, and the Ra = 1e10
    boundary layer spans ~5 rows. `physics.y_grid: gauss` now generates the nodes for the audit, spectra,
    Nusselt and the noise wall mask. The placeholder had put rows 0 and 127 on the walls, which would have left
    them unperturbed. The audit records the stored y and fails on anything but the nodes or the placeholder.
    Evaluation requires the audit to have checked the same family.
  * Audit rerun after pushing e87855e: "y grid: stored uniform (placeholder), used gauss; physics checks
    passed: True". Gate D passed. Subset manifests are on HPC3, to be pulled and committed.
  * Pipeline check (job 59154129, commit 78d062f): **MISMATCH**. Released CNextU-Net scores 0.234 valid /
    0.224 test (published 0.481 / 0.670). It reaches 0.03–0.05 from frame 50 on; the mean comes from the first
    ~20 frames, where the nearly still fluid makes velocity VRMSE 3–4. Released TFNO scores 10.7 / 10.5
    (published 0.857 / 0.657) and ~1.1 on every field even on late windows, which looks like a convention
    mismatch. Both delta and RMS stats are in `stats.yaml`; the pinned trainer supports both
    (DeltaWellDataset, RMSNormalization). Added `scripts/probe_released_conventions.py`, which scores both
    checkpoints under z-score/RMS × state/delta, with persistence as the reference. No training until this
    is explained.
  * Probe on real data (5 valid trajectories): CNextU-Net is right only as z-score next-state (late median
    0.019; persistence 0.204). TFNO is never informative: read as a delta it lands on persistence (0.216).
    On the Mac, its factorized and reconstructed contractions agree to 2e-6. No channel order, transpose,
    flip or field order (40 combinations) makes its output track the input. Upstream issue #49 (open)
    acknowledges outdated paper numbers and Hub checkpoints in "the old orientation". A 2026-11-05 comment
    reports the same FNO/TFNO-only failure on turbulent_radiative_layer_2D. Recorded in D20 and alignment F11;
    the pass criterion needs the owner.
* 2026-11-08: Reconciled with the paper.
  * Same data: server files dated 2024-12-05, official splits, and the v1.0.1 `stats.yaml` equals ours.
  * Same code source, at a later commit. Three upstream issues explain the published numbers:
    1. the paper-era TFNO wrapper dropped its FNO-block outputs (2024-06-03 to e430160, 2025-11-17), so the
       released TFNO is a per-pixel MLP whose block weights never trained;
    2. the v1.0.1 test set was built without normalization (later shown not to be how the published test values were made);
    3. the published validation numbers come from 20 shuffled batches, scored in normalized units.
  * With the paper-era forward, the released TFNO tracks its input (0.97–1.00).
  * Owner's criterion: results at least as good as the paper. `eval-released` now scores ours plus the
    paper-valid and paper-test protocols, and passes when ours ≤ published.
  * Replication set up (cluster/README step 3c): our CNextU-Net and TFNO at 100%, seed 0 (two core runs) are
    trained first and compared with the paper by `rbbench compare-paper`. Criterion: on valid, ours ≤ published
    under the paper's protocol; on valid and test, ours ≤ the released checkpoint under our protocol.
    Learning rates are The Well's own swept values (CNextU-Net 5e-4, TFNO 1e-4; D7). The batch size targets
    The Well's 64 and is chosen from profiling.
  * Pipeline-check rerun (job 59224204): **PASSED**. CNextU-Net 0.234 / 0.224, TFNO 0.305 / 0.300 (published
    0.481 / 0.670, 0.857 / 0.657).
    * Neither paper protocol reproduces the published values (valid 0.70 / 0.68; raw-input test 9.99 / 1.18).
      So the published test values did not come from the public test-set bug, and my first reading was wrong.
      (Wrong for test: normalised units reproduce the test values; see 2026-11-09.)
    * `compare-paper` now judges our runs against the released checkpoint scored identically, not against
      the published values.
  * First profiling job: `compare_upstream.py` passed on the real data (rollout max abs diff 0.0 for every Well
    model; VRMSE equals upstream exactly and NumPy to 1e-7). It then failed to write its JSON because
    `outputs/pilots/` did not exist, which stopped the job before the batch-size profiles. The script now
    creates the folder.
  * Profile (batch 8–64, fp32 and bf16): batch 64 fits every model in fp32 (peak CNextU-Net 58.7 GB, TFNO
    44.9, AViT 7.4, ConvLSTM 23.6). Set `train.batch_size: 64` (The Well's) and fp32 for all (D7, D8).
    Core manifest `tasks/train.jsonl` generated (12 rows); the replication runs are rows 2 (CNextU-Net
    100% s0) and 6 (TFNO 100% s0). Starting them starts the core sweep, so they need the owner's go-ahead.
  * Owner (2026-11-08): replicate the paper first, training as long as needed; the study keeps its budgets.
    The replication is now two separate 24 h runs (`replication.yaml`, `tasks/replication.jsonl`), not core
    rows 2 and 6. The core sweep waits until the replication is done.
  * The first replication attempt was I/O-bound (D23).
    * CNextU-Net: preempted after 359 steps, at 5.75 s per step.
    * TFNO: 7.8 s, then 47 s per step, against 1.42 s and 0.55 s profiled. Cancelled.
    * Cause: upstream `WellDataset` opens every file per sample through fsspec with an 8 MB block cache.
    * Fix: `PersistentWellDataset`, bitwise-identical samples, with loader settings moved to the unhashed
      `runtime` section, more workers and a profiler that reads fresh windows.
    * Manifests regenerated. Replication run IDs are now `…-3b7ecf6f` (CNextU-Net) and `…-7d6f032d` (TFNO).
    * Next: `rbbench bench-data` on a CPU node, then restart the replication.
  * `bench-data` result: the persistent loader is 1.2–1.4× faster than upstream. `/pub` delivers about
    0.5 GB/s into one node at best (97.7 samples/s with 8 workers; 15 workers were slower). With 7 workers,
    CNextU-Net is compute-bound and TFNO runs at ~85% of its compute rate, which is enough for the
    replication. AViT would run at ~half its rate, so the core sweep first needs node-local data or a
    measured shortfall (D23).
  * Owner: only the Nov 12 check-in matters now (pipeline validated, budgets fixed from pilot timings, first
    10% results with a revised plan); the replication is postponed until after it. Two owner decisions:
    1. Budgets count GPU training time only; waiting for data is logged, not charged (D24,
       `train.budget_clock: compute`). Replication run ids changed (`…-9dfed09a`, `…-bb6db502`).
    2. Run the equal-budget learning-rate search, one rate per model (D7, F5): `lr_search.yaml`,
       `tasks/lr_search.jsonl` (9 runs, 20 min of GPU time each on 10%), `rbbench select-lr` (rates plus pilot
       timings). Rates now live in each experiment's `model_overrides`: The Well's in `replication.yaml`, the
       search's in `main.yaml`. `tasks/train.jsonl` is regenerated after the search.
    * `train_a100.sbatch` allows 10 h (AViT needs ~7 h of real time for 4 h of GPU time).
* 2026-11-08 (night): learning-rate search (job array 59374848), 4 of 9 runs finished. Validation VRMSE:
  CNextU-Net 0.841 (1e-4), 0.469 (5e-4); TFNO 0.358 (5e-4), 0.302 (1e-3, top of the grid).
  * Tasks 2 and 3 died at 02:55 UTC from a `/pub` error (`Errno 70 Communication error on send`), not
    divergence. Tasks 6 and 7 were preempted. Task 8 is queued. Resubmit 2, 3, 6 and 7.
  * GPU s/step: CNextU-Net 1.19, TFNO 0.55, AViT 0.19. Between stalls the loader keeps up with every model
    on 10%; waits are `/pub` stalls of 3–21 min that hit both nodes at once (D24, D23).
  * `select-lr` now reports unfinished runs (progress, preempted or stopped), takes timings from them too,
    estimates real time with and without stalls, and writes `lr_search.md` and two figures. Results and
    caveats are in `docs/checkin_2026-11-12.md`.
  * The transfer node `hpc3-xfer` accepts rsync without a new login, so `cluster/pull.sh` works from the
    agent's shell.
* 2026-11-09: learning-rate search done (all 9 runs; jobs 59374848, 59390860, 59393014). Validation VRMSE at
  1e-4 / 5e-4 / 1e-3: CNextU-Net 0.841 / 0.469 / 0.408; TFNO 0.603 / 0.358 / 0.302; AViT 0.646 / 0.332 / 0.257.
  * Every model takes 1e-3, the edge of the grid; the owner kept three rates. Set in `main.yaml`;
    `tasks/train.jsonl` regenerated (10% rows 0, 1, 4, 5, 8, 9).
  * Starting the core runs fixes warmup 500 and the time-cosine schedule (D6), and the `eval` section, which
    is part of the run hash (D15).
  * Milestone 2 written up in `docs/checkin_2026-11-12.md`. Next: the six 10% runs, on the owner's go-ahead.
* 2026-11-09 (later): the released checkpoints reproduce the paper's **test** numbers. Job 59224204's output
  already held it: on the full test set, in normalised units, CNextU-Net scores 0.6688 (published 0.6699) and
  TFNO 0.6634 (0.6566). The 2026-11-08 reading scored test only with raw inputs, so it missed this.
  * The published valid values are still not reproduced (0.70 / 0.68): one random draw per epoch. The
    Hugging Face model cards list those valid values (0.4807, 0.8568) without naming a split.
  * Our physical-unit scores (0.224 / 0.300) are lower only because of the units: VRMSE's eps damps velocity
    on the nearly still first ~50 frames; from frame 50 on both units agree to four digits (D20).
  * Code: the diagnostic columns are now `normalised_vrmse_*` and `raw_input_vrmse_*` (were `paper_valid_*`
    and `paper_test_*`), and `eval-released` judges reproduction in normalised units on both splits.
    `compare-paper` refuses to judge against a `released_check.json` with the old names, so
    `eval-released` must be rerun before the replication is judged. The D2 criterion is unchanged.
  * D20, F11, the methodology, README and check-in notes corrected.
  * Paper rollouts (Table 3): `eval-released` now also rolls each released checkpoint out from frame 0 of
    every trajectory (30 steps, normalised data, as v1.0.1) and reports VRMSE over steps 6–12 and 13–30 in
    normalised and physical units. The paper gives ">10" for every RB model in both windows. Reported, not
    judged; result pending the next `eval-released` run (D20).
* 2026-11-09 (afternoon): the owner submitted the six 10% runs.
  * First attempt (array 59395480): task 0 was preempted after 4 min. Tasks 1, 4, 5, 8 and 9 exited at start
    with "production runs need a clean, committed git tree": the agent's `cluster/push.sh` was copying
    `f42b2e2` while they started, and rsync updates top-level files before `.git/`. No training was lost.
    Afterwards the HPC3 tree was checked equal to `f42b2e2` (files fetched and compared; macOS `openrsync -c`
    dry-runs report false differences). Rule: do not push while array tasks are queued.
  * Resubmitted as array 59398100 (rows 0, 1, 4, 5, 8, 9, `%1`) at `f42b2e2`; task 0 started 10:33 on
    hpc3-gpu-l54-04. The pipeline-check rerun with the paper rollouts (job 59397615) started 10:33.
  * Job 59397615 reached its 2 h limit at 12:32 during the test split.
    * Valid finished at 11:54. Its rollouts from frame 0, in normalised units, over steps 6–12 / 13–30:
      CNextU-Net 39 / 39 and TFNO 155 / 196 (paper: >10). Velocity produces all of it; buoyancy and pressure
      stay below 0.5 (D20).
    * `released_a100.sbatch` now allows 4 h and unbuffers stdout. It is not pushed: the training array is
      queued, so rerun with `sbatch --time=04:00:00`.
  * Free-gpu preempted three training tasks. The array does not retry them, but their state is saved.
    * Task 0 (CNextU-Net 10% s0): at 11:52, after 1543 s of training.
    * Task 1 (CNextU-Net 10% s1): at 12:38, after 860 s.
    * Task 4 (TFNO 10% s0): at 12:40, during startup.
    * Resubmit indices 0, 1 and 4 once squeue no longer lists them.
  * The owner resubmitted them as array 59403878 (rows 0, 1, 4, `%1`), alongside 59398100 (rows 5, 8, 9
    pending). The pipeline-check rerun is job 59403844 (`--time=04:00:00`). All waited with `ReqNodeNotAvail`:
    the backfill scheduler had planned the free A100 nodes (sinfo `mix-`) for higher-priority jobs. The only
    reservation is the maintenance window on 2026-12-14 and 12-15, after the report is due.
  * Owner (2026-11-09): cancel the free-gpu jobs and run the six 10% rows and the pipeline check on the paid
    `gpu` partition with the class account `eecs195221_class_gpu` (shared class allocation, 31,530 of 33,000
    SU left). Wall time is charged, so `/pub` waits cost SUs. These cover 1.6–2.7× the training time
    (`data_wait_seconds`), so expect roughly 6–11 h and 240–440 SU per run, about 2,000 SU in all. The
    rows run in parallel with `--time=14:00:00`. The 100% rows still need separate approval.
* 2026-11-10: results of the paid jobs (array 59407148, job 59407152, commit f42b2e2).
  * Pipeline-check rerun passed. On test, both one-step values are reproduced in normalised units and the
    paper's ">10" rollouts are reproduced (D20).
  * Four 10% runs completed their 4 h. Tasks 0 and 1 resumed from their free-gpu attempts. Short-validation
    VRMSE (64 windows) at 1 h / 4 h:
    * CNextU-Net: s0 1.04 / 0.167, s1 0.77 / 0.178.
    * TFNO: s0 0.51 / 0.310, s1 0.52 / 0.325.
    * Wall time per run: CNextU-Net 4.7 h, TFNO 6.9–7.1 h (TFNO waited 9–10 ks for data).
  * Both AViT runs (tasks 8 and 9) crashed at 02:44 on `/pub` `Errno 70`, at the same moment on two nodes.
    * They had trained 5941 s and 6048 s. `checkpoint_1h.pt` exists, and `last_resume.pt` was saved at 02:19.
    * AViT is data-bound: 30% of its wall time is compute, 12.9 ks of 20 ks is waiting for data.
    * The remaining ~2.35 h of training needs ~8 h of wall time per run.
  * Paid wall time so far: ~35 h of training and ~2.5 h of pipeline check, about 1,500 SU. Finishing AViT
    and evaluating all six runs adds roughly 900 SU.
  * Evaluation needs `tasks/eval_cohort.json`, and D15 (rollout starts) is still to be frozen on
    validation. On valid, the released checkpoints' one-step VRMSE (physical) by start frame is:
    * CNextU-Net: 1.65 (frames 0–9), 1.36 (10–19), 0.71 (20–29), 0.23 (30–39), 0.08 (40–49), ≤ 0.06 from 50.
    * TFNO: 1.38, 0.94, 0.49, 0.21, 0.17, then 0.17–0.25.
    * So start 20 falls in convection onset; 80 and 140 fall in developed convection.
  * The owner resubmitted AViT (rows 8, 9) on the paid partition.
  * Findings log (owner): `docs/report_notes.md` collects every result, cost, run time, training curve and
    incident for the final report (rule 8). `scripts/findings.py` rebuilds `outputs/findings/` from the pulled
    outputs: `runs.csv`, `attempts.csv` (SU estimates), training curves, time breakdown and the released
    rollouts. Provenance now records `SLURM_CPUS_PER_TASK`.
  * The released rollouts' ">10" comes from low Rayleigh numbers. On test, steps 13–30, CNextU-Net's median
    is 69 at Ra = 1e6 and 1.7 at Ra = 1e10; only 34% of Ra = 1e10 trajectories exceed 10.
  * Owner (2026-11-10): report the 10% results also exactly as the paper did, and keep the rollout starts
    `[20, 80, 140]` (D15, option A). The mid-project report uses the 10% / 4 h runs; like-for-like
    comparisons with the paper come later.
    * Every evaluation now also scores the paper's protocol: normalised one-step VRMSE on every test window,
      and the 30-step rollout from frame 0 with window means over steps 6–12 and 13–30. It reuses the frames
      already read, so there is no extra data reading.
    * `aggregate` writes `tables/paper_protocol.csv` (ours, mean ± std over seeds, beside the published value
      and the released checkpoint scored by `eval-released`).
    * Tests cover that the in-pass rollout equals `eval-released`'s and the table's references.
    * Not pushed: AViT (rows 8, 9) is queued. Next: `make-cohort --out outputs/eval_cohort.json` on the login
      node (safe while training runs); after AViT, commit the cohort, push, evaluate row 0 and the
      persistence baseline, then the other rows.
  * Cohort generated on the HPC3 login node into `outputs/eval_cohort.json` (175 test trajectories, 35 regimes
    × 5, starts `[20, 80, 140]`, 30 steps, clean only, sha256 0e6dc760…). Hash checked on the Mac and
    committed as `tasks/eval_cohort.json`; it reaches HPC3 with the next push, after AViT.
  * AViT was cancelled while pending, 4c0d3a8 pushed and checked on HPC3, then resubmitted (array 59428460)
    with the row 0 evaluation (59428461) and persistence (59428462), all on the paid partition.
* 2026-11-11: all four jobs completed.
  * AViT s0 / s1 resumed from steps 28,249 / 29,105 and finished 4 h of training. Short-validation VRMSE at
    1 h / 4 h: 0.468 / 0.161 and 0.418 / 0.167. Wall time 11.1 / 12.2 h over two attempts, 55–60% of it
    waiting for data. All six 10% runs are complete.
  * Row 0 (CNextU-Net 10% s0) test one-step VRMSE: 4 h 0.131 physical / 0.334 normalised; 1 h 0.852 / 2.77.
    Persistence 0.199 / 0.202; released CNextU-Net 0.224 / 0.669.
  * Ours beats the released checkpoint only on the onset frames (< 50). From frame 50 on, the released
    checkpoint is ~25% better (0.048 vs 0.063), so the all-window mean must be reported with the split.
  * Frame-0 rollouts (paper's Table 3, normalised): ours 14.0 / 28.6, persistence 0.27 / 0.50.
  * Study rollouts: the model beats persistence at every step from starts 80 and 140; persistence wins from
    start 20.
  * Paid so far ~2,020 SU. Details in `docs/report_notes.md` section 3. Next: the owner evaluates rows 1, 4,
    5, 8, 9; then `aggregate`.
  * Figures for the report: `scripts/findings.py` now also draws the pipeline check by window and by
    Rayleigh number, the batch-size profile, the data-loader benchmark, pilot vs actual wall time, data-wait
    timelines, the learning-rate schedule, and four evaluation figures (`scripts/findings_figures.py`).
    The index by milestone is in `docs/report_notes.md` section 6.
  * Correction: the model puts too much energy in the smallest scales (ratio ~50 to ~500 above k_x ≈ 100),
    not too little. The log spectral error is dominated by those near-empty bins. `aggregate`'s fig6 now
    drops the Nyquist mode. 136 tests pass; smoke passes.
  * Architecture details for the report: `docs/architectures.md` (all GELU; AdamW 1e-4 weight decay as The
    Well's code; ours vs the paper and the released checkpoints).
  * Numerical-solver baseline (owner request; D25). The data are Dedalus's Rayleigh–Bénard example at 512 × 128,
    so the solver restarts from the models' last input frame:
    * Code: `rbbench.solver_grid` (NumPy grids and spectral resampling), `rbbench.solver_dedalus` (driver),
      `scripts/solver_rollouts.py` (env `rb-dedalus`, with `--selftest`), and `rbbench eval-solver` (scored with
      the models' code; parity test with persistence).
    * Jobs: `cluster/setup_dedalus.sh`, `solver_cpu.sbatch` (35 regimes × 3 starts, 3 resolutions, free
      partition), `solver_score_cpu.sbatch`; figures `solver_vs_models_rollout`, `solver_cost_accuracy`.
    * `pull.sh` leaves the raw rollouts on HPC3 (nearly copies of the test data; rule 2).
    * Dedalus could not be installed on the Mac (no conda), so its side is checked only by the HPC3 self-test.
  * Owner (2026-11-11): the numerical-solver runs move to the end of the project, after the 100% runs; they are
    not part of the mid-project report. Code stays as committed; nothing has run on HPC3.
  * Owner (2026-11-11), reporting the 10% results: the 1 h results are the 4 h run's checkpoint after 1 h (D6;
    dedicated 1 h runs only if needed later), all three failure thresholds side by side (D16, no primary), and
    one-step VRMSE also split into onset (< 50) and developed convection (D26). `aggregate` now writes the split
    and draws all three thresholds in fig3. On row 0 (4 h): 0.369 onset, 0.050 developed (physical).
  * `sacct` pulled (`outputs/sacct_skose.txt`): 2,059 SU billed on the paid partition and 70 GPU-hours in all
    as of 09:47; paid queue waits up to 12–15 h. `scripts/findings.py` now writes `sacct_jobs.csv`,
    `sacct_summary.csv` and `compute_timeline`.
  * Revised plan drafted in `docs/checkin_2026-11-12.md` section 3, for the owner. Core study ~140 GPU-h instead
    of ~100, the difference all data waits; 100% runs estimated at ~2,400 SU.
  * Mid-project report drafted as LaTeX: `reports/midproject.tex`, figures copied by `reports/sync_figures.sh`,
    compiles with `tectonic`. The 10% table has "pending" cells until the evaluations finish. `reports/` is not
    in git (the owner's abstract there is untracked too).
  * Report draft extended (owner's review): training recipe against the paper (same activation GELU, optimizer
    AdamW, loss, batch, precision; different rate, schedule, budget, data), time per run (measured 10%,
    projected 100%, validation and test-evaluation time), spectra figure with the smallest scales marked
    (`eval_spectra_4h_test`), and flow snapshots (`scripts/visualize_rollouts.py`, `visualize_cpu.sbatch`;
    pending until it runs on HPC3 after the evaluations, since a push is needed).
  * The owner reviewed `reports/midproject.tex` and marked "verification needed" points; all are now filled
    from code and upstream sources. Sources:
    * VRMSE formula: upstream `NRMSE(norm_mode="std")` at e63dec8.
    * TFNO bug: introduced in the_well `2d8d7eaf` (2024-06-03), fixed in `e4301602` (2025-11-17); issue #49.
    * Timer: per-step `perf_counter` from batch ready to `cuda.synchronize`.
    * Validation sample: 64 evenly spaced windows, all 35 regimes, 28% onset; the search's 512 share 8.
    * GPU-hour reconciliation: ~135–146 h without contingency.
    * Paper schedule: The Well's configs at e63dec8.
    * Wording: "alternative aggregate" became "physical-field VRMSE". The aggregation is identical; only eps acts
      differently on physical vs normalised fields.
  * Report figures redrawn for print (owner: "not good looking and understandable"): `scripts/report_figures.py`
    writes `reports/figures/fig_*.pdf` at their printed size. No titles inside, shared axes, legend on top,
    neutral text. The learning-rate row is gone from the training figure. The spectra figure is now 3 panels,
    plus a new test-error-by-window figure. `reports/sync_figures.sh` rebuilds them.
* 2026-11-11 (evening): all six 10% evaluations done and verified (12 checkpoints). Pushed 5d72d9a.
  * The push also copied the untracked `reports/` to HPC3. Training refuses a dirty tree, so this must be fixed
    before the 100% runs: commit `reports/` or exclude it from push.sh.
  * Results aggregated (`outputs/tables/`) and written into `reports/midproject.tex` (Tables 5–7, figures with
    all three models), `docs/report_notes.md` and the check-in notes. Flow snapshots wait for
    `visualize_cpu.sbatch`.
  * Flow snapshots done (job 59482062, free CPU): CNextU-Net tracks the plumes, TFNO blurs them and grows a warm
    bottom layer, AViT shows patch-sized block artifacts. Added as Figures 6–7 of `reports/midproject.tex`.
  * Final `sacct` for the 10% study: 2,160 SU billed and 72.6 GPU-hours in all.
* 2026-11-11 (night): the owner asked for dedicated 1 h runs at 10%. Until now the 1 h results were checkpoints
  of the 4 h runs, with the learning rate at 85% of its peak.
  * `tasks/train_1h.jsonl`: 6 rows, same recipe, cosine ending at 1 h, new run ids.
  * Estimate: ~12 GPU-h of training wall time plus ~2.5 GPU-h of evaluation, about 600 SU on the paid partition.
  * Commands are in `cluster/README.md` section 9.
* 2026-11-12: the six dedicated 1 h runs finished (array 59487190, paid, one attempt each, ~305 SU).
  * Short validation: CNextU-Net 0.33, TFNO 0.30–0.33, AViT 0.22. The 4 h runs' 1 h checkpoints were 0.77–1.04 /
    0.51–0.52 / 0.42–0.47.
  * Test evaluation next: `eval_a100.sbatch` with `MANIFEST=tasks/train_1h.jsonl`.
* 2026-11-12: mid-project report revised after an independent critique (owner).
  * Corrected:
    * Spectral numbers are now per wavenumber, matching the figure: CNextU-Net 0.80–1.57 below k_x = 100.
    * Seed spread is stated as a standard deviation: ≤ 0.006 at 4 h, up to 0.18 at 1 h.
    * Memory is labelled allocated (reserved).
    * Billing is split paid/free: 54.2 + 18.3 GPU-h, which explains 2,160 SU.
    * Table 9's CNextU-Net SU is explained.
    * The failure table's heading is reworded, and the spectrum calculation is defined.
  * Added `fig_rollouts`: VRMSE vs step, and Kaplan–Meier survival at threshold 1.
  * Moved to appendices: the run table, time table, timer, validation sample, loader figure, TFNO history and the
    Ra = 1e10 snapshots.
  * Figure labels and the colorbar ("Buoyancy b") are clearer, and full commit SHAs are cited. Numbers are in
    `docs/report_notes.md`.
* 2026-11-12: report reframed around the project's aim (owner): which model is useful under limited data and
  compute, with inference speed as a practical comparison.
  * Summary: added the aim, and findings on accuracy, returns on training time, cost to train, cost to use and
    negative results.
  * Setup: the 10% subset, frame spacing (dataset card) and an inference-time definition.
  * New `fig_accuracy_cost` (error against training time, GPU time held per run and inference time). The cost
    table gains GPU time held per run and inference memory.
  * New "which model under which constraint" table (`tab:choice`). The plan names the accuracy–cost curves at both
    data fractions.
  * Numbers are in `docs/report_notes.md`.
* 2026-11-12: the owner dropped the dedicated 1 h runs from the reports (never promised); the 1 h checkpoints of the
  4 h runs stand (D6). Report changes:
  * Table 5 gains 1 h rollout rows, and Tables 4–5 bold the best model at each budget.
  * New paragraph "With only one hour of training": AViT is best for one-step predictions, TFNO for rollouts,
    and CNextU-Net varies most between seeds.
  * The choice table gains a 1 h row, and the summary bullet is updated.
  * Mentions of the dedicated runs are removed from the plan and deliverables.
* 2026-11-12: plausibility review of the 10% results (owner request); the report now carries these
  qualifications:
  * TFNO is fastest only at batch 1. With batched forecasts AViT is cheapest per sample (0.89 / 3.15 / 6.74 ms at
    batch 64, from the profile).
  * fp32 favours TFNO: bf16 speeds up a training step 1.7× for CNextU-Net and 2.2× for AViT.
  * The 1.3× gap to the released CNextU-Net is not a data-scaling estimate: its schedule was probably not
    annealed (≤ ~25 of 200 epochs).
  * Seeds share one fixed 10% subset.
  * Table 6 gains a batch-64 column; the findings section gains a Caveats bullet.
  * Optional work added to the plan: a second subset draw, and batched inference timing.
* 2026-11-12: `reports/midproject_short.tex` written (owner): a shorter mid-project report.
  * The main body is ~7 pages, against ~11, and is framed by the aim (useful under limited data and compute).
  * It adds an inductive-bias column to the model table and a new section, "Why the Families Behave
    Differently", which ties the results to spectral truncation, locality and multi-scale structure, patching,
    one-step training vs rollouts, persistence and the metric, and data vs compute. New citations: FNO, PDEArena,
    spectral bias, PDE-Refiner, Brandstetter et al. 2022 and McCabe et al. 2023, all verified on arXiv.
  * Metric details, the recipe, the TFNO bug, accounting, the learning-rate search, training curves, the
    per-window test figure and the Ra = 1e10 snapshots moved to appendices.
  * `midproject.tex` is kept as the full version.
* 2026-11-12: field-wise VRMSE (promised in the abstract) is added to the long report (`tab:fields`).
  * In developed convection buoyancy is the hardest field.
  * The onset deficit against persistence is a velocity effect: on buoyancy all three models beat persistence.
  * The findings, the choice table and the test-evaluation sentence carry this qualifier.
  * The remaining deliverables now list only the Nusselt error.
  * The grammar slip in the opening paragraph is fixed.
  * The short version is no longer maintained (owner).
* 2026-11-12: new "Additional Analysis" section in the long report (`sec:extra`), with error by Rayleigh number and
  heat transport (`fig_by_rayleigh`, `tab:nusselt`).
  * Nusselt errors are now reported as medians and as the error of the rollout-averaged Nu. The means were
    dominated by near-zero and negative instantaneous true values.
  * A findings bullet was added, and the remaining deliverables were updated.
* 2026-11-12: report checked against the course's check-in items (problem and goal, data, method, progress, issues,
  plan); the owner keeps the long format. Added to `reports/midproject.tex`:
  * Setup: the physical system (heated layer; Ra and Pr defined, with their values; onset and developed
    convection) with `fig_system` (true buoyancy at Ra = 1e8 and 1e10), a fuller data paragraph (367 GB,
    1,400 / 175 / 175 by trajectory, 40 / 5 / 5 per regime, grid, what validation is used for), and "Method and
    baselines": persistence and the released CNextU-Net, the planned Dedalus baseline on coarser grids, and
    candidate baselines (linear extrapolation, climatology, DMD; McGreivy & Hakim 2024 and Schmid 2010 cited).
  * Appendix B: the vertical-grid identification.
  * New section "Issues" (`tab:issues`, `fig_time`: where each run's GPU time went) with questions for feedback.
  * Revised Plan: "Changes since the abstract" (budget clock, estimate, baselines, pipeline check, training
    settings, evaluation, optional work); the solver baseline is step 3 of the next steps.
* 2026-11-12: `reports/midproject_short.tex` re-created (owner): the long report reorganised, with nothing removed.
  * The main body keeps what the check-in asks for and the abstract's three milestones: goal, setup (system, data,
    task, models, training, baselines, metrics), milestones 1-3 (training curves, one-step and rollout tables,
    snapshots), findings, open issues and the revised plan.
  * Moved to new appendices: rollout curves, field-wise error and spectra (F); accuracy against cost and the
    choice table (G); the Rayleigh / Nusselt analysis (H); resolved or handled issues, split from the issues
    table (I); `fig_system` (J).
  * Main body 11 pages instead of 16 (25 in all). A word count of the two sources shows no text lost; only
    references to the moved parts were added. Later edits to the long report are not carried over automatically.
* 2026-11-12: `reports/midproject_short.tex` condensed further (owner): main body 6 pages instead of 11 (25 in all).
  * The main body follows the check-in items: goal, problem and data, method and baselines, milestones 1-3
    (training curves, one-step and rollout tables, example predictions, a short summary), open issues with the
    questions for feedback, and the revised plan with the changes since the abstract.
  * Repetition removed: the milestone list at the top, the long Findings section (now a five-bullet summary) and
    the long plan bullets. The issues table has 3 columns and open issues only.
  * The original detailed paragraphs moved to the matching appendices: system, data and baselines (new App. A),
    training, learning rate and precision (B), VRMSE and failure horizon (C), the onset observation with the
    released-checkpoint figure (E), the budget clock (F), the full results discussion (G) and the full issues
    table with `fig_time` (J). Every number of the previous version is still in the file.

* 2026-11-12: "Where feedback would help" (the four questions for the professor) removed from both reports (owner).
* 2026-11-12: long report, Issues section: new paragraph "Which one-step number to lead with" and `tab:headline` (onset windows give 87% of the released CNextU-Net's all-window mean, 96% under the paper protocol; three comparisons that reverse between all windows and developed convection).
* 2026-11-12: long report, "Which one-step number to lead with" now states that The Well paper reports the all-window mean (normalised fields; reproduced by the pipeline check), so its published values are dominated by onset windows too.
* 2026-11-12: both reports quote the paper's values at its precision (test 0.6699 / 0.6566 against our 0.6688 / 0.6634) and now give the paper's validation values (Table 5: 0.4807 / 0.8568; ours 0.7006 / 0.6754 on the full validation split, not reproduced). The milestone line's "within 1%" was wrong for TFNO (1.04%); now "within 0.2% and 1.0%".
* 2026-11-13: `fig_system` redrawn (owner: "a bit off"). The panels are stacked at full width, since side by side
  they were too small for the Ra = 1e10 structures. The colour scale is a square root, because on a linear scale
  the interior (b ≈ 0.1–0.3) was almost black. Wall, gravity and periodicity labels and two plume pointers were
  added, with Gouraud shading and a 400 dpi raster in the PDF. Caption updated; the long report is now 24 pages,
  the last holding only references.
* 2026-11-13: owner's subsection "Rayleigh–Prandtl Parameter Regimes" (`app:rb_regimes`) added to Appendix B of the
  long report, then moved to its own appendix, Appendix A (owner); the later appendices shift by one letter. Its values (Ra, Pr, δb0 ∈ {0.2,…,1.0}, seeds 40–49, 1,750
  trajectories, 200 steps, 512 × 128) were checked against the dataset card at e63dec8. Report now 25 pages.
* 2026-11-13: long report, Milestone 1 table (`tab:released`) gains the released TFNO row (0.6634 vs 0.6566; rollouts
  142 / 169 vs >10), marked as scored with its paper-era forward pass; details stay in the TFNO appendix (owner).
* 2026-11-13: long report, Setup's "Physical system" simplified (owner): Ra and Pr named in words, value ranges and a
  pointer to Appendix A. The Ra formula and its symbols, Pr for air and water, κ and ν in data units, no-slip walls
  and the initial condition moved to Appendix A, retitled "Physical System and Rayleigh–Prandtl Regimes". 24 pages.
* 2026-11-13: Appendix A of the long report shortened to two paragraphs (owner): Ra and Pr in one equation, value sets
  and the trajectory count inline; every value kept.
* 2026-11-13: Appendix B (training recipe) of the long report rewritten as explanation, without file paths or commit
  hashes (owner): task and loss, optimizer, schedule (ours on the compute clock; The Well's per epoch from 0.1·lr,
  checked in its pinned scheduler), checkpoints and seeds (validation is monitoring only), the learning-rate search,
  the released CNextU-Net's epoch estimate, and the software. Both tables kept. Note: tectonic's console does not
  show undefined references; check the log (`--keep-logs`).
* 2026-11-13: commit numbers removed from the long report's main body (owner): "Models" and "VRMSE" paragraphs. They
  remain only in the TFNO appendix and the reference list.
* 2026-11-13: "Additional Analysis" (`sec:extra`: error by Rayleigh number, heat transport) moved from the long
  report's main body to Appendix G, before "Additional Figures" (now H) (owner). Its two references now read
  "Appendix". Main body ends on page 15; 25 pages in all.
* 2026-11-13: long report, Setup: "Physical system" now describes only the physics (owner). The regime values
  (5 Ra × 7 Pr), the initial condition and the dataset citation moved to "Data", which no longer repeats them
  elsewhere.
* 2026-11-13: long report, Setup's "Training" paragraph rewritten for clarity and split into "Training" and "Seeds"
  (owner); same facts.
* 2026-11-13: long report, "Seeds" paragraph shortened to two sentences (owner).
* 2026-11-13: long report: section "Issues" renamed "Issues and Decisions for the Final Submission" (owner). The
  planned baselines (Dedalus on coarser grids, linear extrapolation, climatology, DMD) moved from "Method and
  baselines" to its new subsection 6.1 (`sec:planned_baselines`); "Method and baselines" keeps persistence and the
  released CNextU-Net and points to 6.1.
* 2026-11-13: long report, section 6 split into 6.1 "Decisions for the Final Submission" (`sec:decisions`: baselines to
  add, which one-step number to lead with) and 6.2 "Issues" (`sec:issues_met`: intro, issues table, GPU-time figure)
  (owner). "Method and baselines" now points to 6.1.
* 2026-11-13: long report, "Method and baselines": persistence is the only reference for now; The Well's released
  CNextU-Net and TFNO (100% data, 12 h H100) are named as references for the final report, with the TFNO-bug caveat
  (owner). The results tables still carry the released CNextU-Net row.
* 2026-11-13: long report: the Setup's VRMSE paragraph now says briefly why we lead with the physical-field VRMSE
  (fixed before training, i.e. in the methodology since 2026-10-22; less onset-dominated; agrees with the paper
  protocol in developed convection). Appendix C explains it in detail (owner): onset vs developed in plain terms
  with the frame-50 cut, why VRMSE blows up at onset, how ε differs between the two units, `tab:units` (0.766 /
  2.510 onset, 0.0382 / 0.0383 developed, 0.224 / 0.669 all, 87% / 96% onset share), the rollout protocols, and
  the reasons. 26 pages.
* 2026-11-13: long report, "Method and baselines": the released CNextU-Net is named as the full-data reference shown
  in the results (not a baseline to beat), and why only CNextU-Net: the released TFNO has the Fourier-layer bug,
  and The Well fixed the code (2025-11-17) but never released a retrained TFNO (Hugging Face
  polymathic-ai/TFNO-rayleigh_benard has one upload, 2025-03-28, checked 2026-11-13; issue #49 still open). A working
  full-data TFNO comes from our 100% runs (owner).
* 2026-11-13: long report, "Method and baselines" rewritten as one consistent account (owner): two references in the
  results, persistence (the baseline to beat) and the released CNextU-Net (full-data reference point, also the
  pipeline check); then why the released TFNO is not a reference, and the planned baselines (6.1).
* 2026-11-13: long report, model table (`tab:models`): the Normalisation column removed (owner).
* 2026-11-13: long report, `tab:models`: columns spread evenly over the line width (`tabular*` with `\extracolsep{\fill}`), so the right side has no empty gap (owner).
* 2026-11-13: long report, the difference between the physical-field VRMSE and the paper protocol rewritten in plain terms (owner): Setup's VRMSE paragraph (now two paragraphs) and Appendix C's "Why VRMSE is large during onset" and "How the two variants differ" explain epsilon as the constant that stops division by zero, which rescaling leaves unchanged; "floor" wording removed.
* 2026-11-13: long report, Setup's VRMSE paragraph simplified to one short paragraph (owner); the training standard deviations moved to Appendix C. Appendix F's (Additional Analysis) dangling reference to the removed `app:pipeline` appendix now points to Milestone 1 (`sec:m1`), where that observation now sits.
* 2026-11-13: long report, `fig_released_by_window` (Fig. 2) redrawn with the paper protocol only (owner): one full-width panel; the physical-field panel and its caption mention removed. The text's claims about it hold under the paper protocol (released TFNO vs persistence: onset 2.05 vs 0.13, developed 0.190 vs 0.226).
* 2026-11-13: long report, Milestone 1 observations: the Rayleigh-number bullet now says how it shapes the reporting (owner): the frame-0 rollouts are named, the low-Ra values are linked to later onset (next bullet), and errors are reported per Rayleigh number (Appendix F).
* 2026-11-13: long report, commit numbers are now links to the commits on GitHub (owner): Appendix D (TFNO) `2d8d7eaf`, `e4301602`, `e63dec8`, and the hashes in references [12] and [13]. All three commits checked through the GitHub API (dates and messages match; `e63dec8` is 29 commits after the fix). The links are clickable but not coloured (`hidelinks`).
* 2026-11-13: long report, Milestone 2: "Resource accounting" rewritten in plain terms as "Budget and cost" (what the budget clock counts, what the job holds and is billed for, queue time), and "Budget clock" (why) moved directly after it, before "Learning rate" (owner).
* 2026-11-13: long report, Milestone 2 keeps only what matters for the study (owner): "Budget and cost" and "Budget clock" merged into "Training budget" (active GPU time, why not elapsed time: data supply ~98 samples/s vs TFNO 116 and AViT 330, and allocated GPU time defined as training plus data waits and overhead). Cluster-specific details moved to Appendix E (Resource Accounting): the file-system stalls (new "Shared storage" paragraph), service units and queue time (added to "Billing"). Learning rate and batch size/precision unchanged.
* 2026-11-13: long report, `tab:time` (Appendix E): the two queue-wait rows removed; the caption now says queue waits are not included and gives their range for the 10% runs (0.1-8.8 h before training, 1-14 h before evaluation). The Billing paragraph no longer points to the table for queue time (owner).
* 2026-11-13: long report: main-body references to appendix tables now read "Appendix Table N" (owner): Tables 11 (learning-rate search), 14 (10% runs), 15 (time per run) and 16 (GPU-hours). The redundant "Appendix B" / "Appendix E" next to Tables 11 and 16 dropped.
* 2026-11-13: long report: `fig:testwindow` (one-step test VRMSE by window) moved from Appendix H to Milestone 3, directly after the Test evaluation paragraph (now Fig. 4); the paragraph cites it without "in Appendix", and the Additional Figures appendix now introduces only the Ra = 1e10 snapshots (owner). Report now 25 pages.
* 2026-11-13: long report, Milestone 3 "Rollouts" paragraph rewritten in shorter sentences, as three paragraphs (what a rollout is and why the ranking changes; model results; persistence and the paper protocol) (owner). Same numbers; the 89% / 63% are now stated as over all three start frames.
* 2026-11-13: `eval-baseline --released cnext_unet` (owner): the released CNextU-Net goes through the study evaluation (same cohort, rollouts from frames 20/80/140, failure horizons, spectra, physics) and writes `outputs/baselines/released/cnext_unet/evaluations/`, so Table 4 can get its released row. Until now the released checkpoints were scored only by `eval-released` (one step and the frame-0 rollout). Job: `sbatch --array=0 --export=ALL,RELEASED=cnext_unet cluster/slurm/eval_a100.sbatch` (about 0.5 GPU-h; cluster/README.md section 6). New test checks the cohort rollouts, the checkpoint provenance, and that its one-step rows equal the pipeline check's. 147 tests pass; smoke passes.
* 2026-11-13: long report, Milestone 3 "With only one hour of training": the dense paragraph replaced by a three-sentence summary and `tab:onehour` (Table 5): one-step VRMSE (all / onset / developed), rollouts (below 1 for all 30 steps, steps ahead of persistence from developed flow, VRMSE at step 30), and seed 0 / seed 1, each with a one-line finding (owner). Numbers checked against the outputs (steps ahead of persistence 14 / 21 / 12 recomputed); CNextU-Net seed 0 keeps 0.2% of rollouts below 1, not "none" as the paragraph said.
* 2026-11-13: long report, "Cost to train" bullet: why AViT needs a seventh of the training memory (patch embedding to 32 x 8 tokens vs full-resolution layers in CNextU-Net and TFNO; activations, not parameters, dominate) and that the patches cost detail (Fig. 8) (owner). The rough activation count is in `docs/report_notes.md` (Throughput and memory).
* 2026-11-13: long report, "Accuracy against cost" bullets shortened (owner): same numbers; dropped the "demand per GPU-second" remark, the 114 ms detail, the 3.5x / 7.6x ratios and the Dedalus data-generation-time comparison (now one sentence pointing to the planned solver baseline, Section 6.1). The AViT-memory explanation added earlier is no longer in the file (removed by the owner); it stays in `docs/report_notes.md`.
* 2026-11-13: double penalty (course Lecture 10, owner). Report: a paragraph in Rollouts and "Pointwise error and the failure thresholds" in Appendix C (1 = the mean, ~1.41 = realistic but displaced, 2 and 5 = breakdown; TFNO flattered by smoothness; persistence implies r ~ 0.6-0.85 at step 30), caveats on TFNO's one-hour rollout lead (Findings, choice table, Caveats), the plan's Evaluation bullet, and Gilleland et al. 2009 (checked via Crossref). Code (D27): `correlation` per field and field mean in every rollout row, `rollout_corr_mean_at` and `high_correlation_time` (0.8 / 0.9 / 0.95, by start frame) in the summaries, same columns in the solver scoring; thresholds in code, not the hashed eval config; `FORCE=1` for `eval_a100.sbatch` re-evaluates finished runs (cluster/README.md section 6). Tests: correlation against NumPy, the displaced-blob case (VRMSE sqrt(2), r ~ 0), the evaluation outputs, solver = models.
* 2026-11-13: double penalty reported only as a plan item for now (owner): the Rollouts paragraph, the Appendix C paragraph "Pointwise error and the failure thresholds" and the TFNO caveats (Findings, choice table, Caveats) removed again; the Revised Plan Evaluation bullet explains it briefly (with Gilleland et al. 2009) and names correlation and high-correlation time for the final report. The evaluation code (D27) stays. Also fixed: the plan's Baselines bullet pointed to Section 1 (Setup) for the candidate baselines, now Section 6.1.
* 2026-11-13: long report, Milestone 3 "Physical fidelity" rewritten shorter (owner): what the spectrum ratio shows and what it cannot, one bullet per model with the same numbers, the MSE/spectral-bias explanation and the two cautions (tiny true energy at the finest scales; persistence's fixed spectrum). Nothing dropped.
* 2026-11-13: long report, Findings section shortened so it no longer repeats the choice table (`tab:choice`, unchanged) (owner): one opening sentence pointing to the table; bullets cut to what the table does not say (Accuracy: 1.3x the released model, not a data-scaling estimate, buoyancy hardest, onset errors from velocity; Training time: 38 / 12 / 9% gains; Cost: storage limits AViT, 11-12 h held, every model forecasts in under 0.25 s); "With only one hour", "Cost to use" and "Negative results" dropped as covered by the table. Rayleigh/heat-transport and Caveats bullets unchanged.
* 2026-11-13: long report, Section 6.1 "Decisions for the Final Submission" rewritten as five numbered questions for the professors, each with context, cost and our default (owner): (1) numerical-solver baseline vs the three cheap baselines; (2) additional physics checks (divergence, buoyancy range, wall conditions, domain-mean buoyancy; now: Nusselt and spectra); (3) a full-length TFNO on all the data (paper's 12 h H100, about 30-40 h on an A100; roughly 50-90 GPU-hours held, 2,000-3,600 SU, estimated from the ~98 samples/s supply vs 117 needed plus stalls); (4) non-pointwise measures (double penalty; correlation and high-correlation time implemented, 10% re-evaluation ~4 GPU-h; scale bands, statistics); (5) which one-step number leads (`tab:headline` kept). Revised Plan bullets (Baselines, Evaluation, Optional) and next step (3) now point to 6.1 instead of repeating it; the optional 24-hour CNextU-Net + TFNO runs are replaced by question 3.
* 2026-11-13: long report, Section 6.1 question 5 reworded (owner): "Is it acceptable to rank the models by their error in developed convection, rather than by the paper's single number over all windows?", with what we did spelled out (physical fields reduce but do not remove the onset effect; onset and developed reported separately; ranking by developed; all-window mean only for the paper comparison) and the reversal example (0.136 vs 0.224 all windows, 0.050 vs 0.038 developed).
* 2026-11-13: long report, Section 6.1 question 5 asks what to do rather than "is it acceptable" (owner): report the one-step error as the paper's all-window number, as separate numbers before and after frame 50, or both as now (the item no longer states a default; owner).
* 2026-11-13: long report, Section 6.1 question 5 rewritten (owner): short question "How should we report the one-step error?"; the paragraph explains the paper's all-window number, why onset dominates it, that we report both (all-window mean and the split at frame 50, ranking by developed), the reversal example, and ends by asking whether to keep both or lead with one.
* 2026-11-13: long report, Section 6 (owner): two questions moved from the issues table to 6.1, now seven questions: (6) multi-step rollout training (pushforward trick, Brandstetter et al. 2022; default: keep one-step training) and (7) extending the learning-rate search to 5e-3 and 1e-2 (~6 GPU-h; a new rate would mean retraining the 10% runs; default: keep 1e-3). Questions carry labels (`q:baselines`, `q:tfno`, `q:physics`, `q:pointwise`, `q:onestep`, `q:rollout`, `q:lr`), so the Revised Plan's "question N" references follow any reordering; the plan's training-settings bullet points to question 7. 6.2: the rows on one-step targets and the learning rate (moved), and on VRMSE during onset and the released TFNO (covered by questions 5 and 2) removed; the intro says these issues need no decision, unlike 6.1.
* 2026-11-13: long report, Revised Plan (owner): "Next steps" removed; "Remaining deliverables" is now "Deliverables remaining for the full report", minimal: the six 100% runs evaluated as the 10% runs were and the 10% vs 100% comparison at 1 and 4 hours; further additions depend on Section 6.1.
* 2026-11-13: released CNextU-Net evaluated through the study evaluation (job run by the owner; pulled; 525 rollouts, cohort hash matched, physics audit passed, one-step 0.2238 = pipeline check). Report Table 4 released row filled: VRMSE after 30 steps from frames 20 / 80 / 140 = 1.65 / 0.63 / 0.51; below VRMSE 1 / 2 / 5 through step 30 = 0.77 / 0.82 / 0.90. Finding (docs/report_notes.md section 3): better one step than our 10% CNextU-Net but less stable over rollouts (0.63 / 0.51 vs 0.53 / 0.40; 77% vs 89% below 1).
* 2026-11-13: correlation and high-correlation time made opt-in (owner: not default runs; to be decided for the final report). `evaluate(..., with_correlation=False)`, `--correlation` on eval-task / eval-baseline / eval-solver, `CORRELATION=1` for eval_a100.sbatch; without it the outputs are exactly as before. Tests: off by default; on, the evaluation and the solver scoring agree. 153 tests pass; smoke passes. Report: the owner commented out questions 4 (pointwise) and 7 (learning rate); the plan's references to them (Evaluation bullet, training-settings bullet) removed, the count is "Five questions", and the now-uncited Gilleland et al. reference is commented out. D27, cluster/README.md and docs/report_notes.md updated.
* 2026-11-13: long report, Section 6.1: the five active questions shortened to 4-6 lines each (owner), keeping for each the reason, the options with their cost and the default: solver vs cheap baselines; full-length TFNO (30-40 h on an A100, 50-90 GPU-hours held, 2,000-3,600 SU); physics checks; one-step reporting (87% onset share, reversal example); rollout training. Intro: "where we have one, the default". The commented-out questions are untouched.
* 2026-11-13: long report, appendices shortened (owner): prose rewritten from about 4,400 to 2,800 words (tables and figures checked byte-identical, 11 blocks); the report is 22 pages instead of 24. Removed as repetitive or beyond what a reader needs: the Optimizer paragraph (in Table 10), The Well's schedule restated, timer implementation details (perf_counter, pinned memory), the validation-index formula and the 8 shared windows, billing per core-hour, the TFNO and AViT ranges by Rayleigh number, and some caveat sentences; onset, the two VRMSE variants and the storage / billing / pilot paragraphs each merged into one. Backup of the previous version: scratchpad midproject_before_appendix_trim.tex.
* 2026-11-13: long report, Fig. 2 (`fig_released_by_window`): x-axis now ends with a 195 tick, and the caption explains it (owner): 200 frames (0-199), four input frames predict the next, so the last window starts at 195; 196 windows per trajectory.
* 2026-11-13: long report, Milestone 2 "Training budget": the reason for counting GPU time shortened to two sentences (owner); the storage rates (98 vs 116 / 330 samples/s) are left to Fig. 10 and Appendix E. The term "allocated GPU time" is kept, since later sections use it. Its two main-body references to Fig. 10 now read "Appendix Fig. 10".
* 2026-11-13: why TFNO trails (owner question; `docs/report_notes.md` section 3, "Why TFNO trails the other two"). It saturates by 1 h: the dedicated 1 h runs equal the 4 h runs. Its Fourier layers keep k_x in [-8, 7] and k_y in [0, 8] (n_modes [16, 9], checked on the pinned neuraloperator), but 87-95% of the true one-step change in b and w lies above that cutoff (2 saved snapshots). Its step-1 error sits there: buoyancy at Ra = 1e8, fine-scale error 0.384 of persistence's total, against 0.034 for CNextU-Net. Not the paper-era bug. Wall-error check inconclusive for one step. Possible checks are listed; none run.
* 2026-11-13: long report, new Appendix E "Why Our TFNO Trails the Other Two Models" (`app:tfno_gap`; owner), after the TFNO-bug appendix; Resource Accounting and Additional Analysis shift to F and G. Contents:
  * TFNO plateaus: training-time evidence only, without the dedicated 1 h runs.
  * The Fourier cutoff (|k_x| <= 12.6, 99% of its parameters in the kept modes) and `tab:tfno_scales`: the scale split of one-step buoyancy error, from 2 snapshots, recomputed with exactly the kept modes.
  * Other causes, not separated.
  * Test evaluation now points to the appendix. The Physical fidelity bullet said TFNO keeps "16 lowest modes in each direction (k_x ≲ 25)"; it keeps n = -8..7 in x, so now |k_x| <= 12.6.
* 2026-11-14: `reports/midproject.tex` contained a second full copy of the report, pasted just after `\label{sec:setup}` (file saved 14:29, two `\end{document}`). Merged into one document that keeps both sets of the owner's edits:
  * from the surrounding copy: the reworded baselines sentence, and the "paper protocol" sentence commented out;
  * from the pasted copy: three `\newpage` lines (before "Data.", "Field-wise error" and "Accuracy against cost").
  * Backup of the duplicated file: scratchpad `midproject_duplicated_20261114.tex`.
* 2026-11-14: long report, contents list before Setup (owner): "Contents" in two columns on page 1. Left: Sections 1–7 with 6.1 and 6.2, and References. Right: Appendices A–G. Every entry links to its section (hyperref). Compact entry spacing, ragged right, no hyphenation (`\compactcontents` in the preamble, `multicol`). 23 pages.
* 2026-11-14: long report, contents list simplified (owner): main Sections 1–7 only, one full-width line each with dotted leaders. Subsections 6.1/6.2, References and the appendices are no longer listed; the appendix writes `\stopcontents` into the .toc. `multicol` removed. Setup starts on page 1 again; 23 pages.
* 2026-11-14: long report, the formal "Contents" list replaced by a paragraph "Structure of the report" (owner): "The rest of the report is organised as follows", then one bullet per main section (1–7), each a linked `\ref` with one line on what it covers. The contents machinery was removed from the preamble and the appendix. Still 23 pages.
* 2026-11-14: long report, "Structure of the report" rewritten as one inline paragraph with the section titles in italics and a few words each (owner); the bullet list is gone.
* 2026-11-14: long report, back to a contents list (owner), now compact: a bold run-in "Contents." with Sections 1–7, one line each (number and title in bold, page number in grey right after the title, no dotted leaders); subsections, references and appendices not listed (`\compactcontents`, `\stopcontents`). It replaces the "Structure of the report" paragraph.
* 2026-11-14: long report, the compact contents list now also lists References and, under an "Appendices" label, Appendices A–G (owner). Same format: grey page number after the title. `\stopcontents` replaced by `\appendixcontents`. It all fits on page 1 under the owner's heading "Structure of the report".
* 2026-11-14: long report, contents entries back to dotted leaders with the page number at the right margin (owner); still compact (1pt between entries), with References and Appendices A–F. The owner commented out the "Why Our TFNO Trails" appendix, so its two main-body pointers (Test evaluation, Physical fidelity) were removed; the corrected cutoff |k_x| <= 12.6 stays. The analysis remains in `docs/report_notes.md`. 22 pages.
* 2026-11-14: long report, 4pt of space between the "Structure of the report" line and the contents list (owner).
* 2026-11-14: long report, Setup "Task" paragraph now states the study task (owner): which of the three families forecasts RB convection most usefully under limited data (10% now, 100% in the final report) and training time (1 or 4 h on one A100), measured by one-step and 30-step accuracy and cost to train and use. The forecasting task (4 frames -> next frame, autoregressive rollouts, 196 windows per trajectory) is kept inside it.
* 2026-11-14: long report, Appendix A (Physical System Details) trimmed to what the main text lacks (owner): the Boussinesq equations with no-slip walls, the Ra and Pr formulas and symbols, Pr for air and water, kappa and nu in data units, the exact Ra and Pr sets, and the 5 amplitudes x 10 seeds per regime. Facts already in Setup (box, walls, 1,750 trajectories, 200 frames, grid, initial condition, meaning of Ra) were removed.
* 2026-11-14: long report, Fig. 2 caption shortened (owner): what is plotted and what the shading means, with a pointer to the metric appendix for the frame-50 cut. Removed as said elsewhere: the window definition (Setup, Task), why the cut is at 50 (appendix), the persistence definition (Setup) and the TFNO bug (the paragraph above).
* 2026-11-14: long report, metric appendix, 'Why we lead with the physical-field VRMSE' rewritten (owner): it now says why the paper protocol's single number is a poor headline. Its smaller effective epsilon lets onset give 96% of the released CNextU-Net's all-window mean, and it reverses comparisons: AViT looks better than CNextU-Net at 4 h (0.298 vs 0.349), though CNextU-Net is 1.5x better in developed convection (0.050 vs 0.075). The 'fixed in our evaluation plan before training' argument was removed.
* 2026-11-14: long report, metric appendix: 'Why VRMSE is large during onset, and how the two variants differ' and 'Scoring with physical-field VRMSE' merged into one paragraph under the owner's title (owner). Mechanism, then the consequence (96% vs 87% onset share; can rank models differently, Table headline), then what we report. The repeated mechanism and the twice-stated 'the two agree in developed convection' removed.
* 2026-11-14: long report, Milestone 2: new paragraph 'Budgets for the final submission' (owner). It covers the 1 h and 4 h budgets (the 1 h result is the 4 h run's checkpoint) and the 12 core runs (48 h of active training; six 10% done, six 100% to go). Allocated time per run: pilot prediction 6.0 / 8.0 / 9.7 h, 10% measured 5.2-6.0 / 6.9-7.1 / 11.1-12.2, 100% projected 5.5-6.5 / 7.5-9 / 14-17. Core study about 131-142 allocated GPU-hours, 72.6 used. Numbers from tab:time and tab:budget; no SU (cluster detail, left to the appendix).
* 2026-11-14: long report, Milestone 2 'Budgets for the final submission' shortened to three sentences (owner): the 12 runs (six 10% done); hours held per run (10% measured, pilots, 100% projected); and the core-study total. The 1-hour-checkpoint explanation was dropped, since Setup's Training paragraph has it.
* 2026-11-14: long report, the GPU-hours table (`tab:budget`) moved from the resource appendix into Milestone 2, right after 'Budgets for the final submission' (owner); now Table 3. References in that paragraph and in the Revised Plan now read 'Table', not 'Appendix Table'. The 100% row points to Appendix Table tab:time for its projection. Note: the merge of the two VRMSE paragraphs in the metric appendix is no longer in the file (they are separate again, probably from an editor save); not redone.
* 2026-11-14: long report, Milestone 2 'Budgets for the final submission' cut to two sentences now that Table 3 shows the breakdown (owner): the 12 runs (six 10% done), then the core-study total with pointers to Table 3 and Appendix Table tab:time. The per-run hours (measured, pilot, projected) remain in Appendix Table tab:time and the appendix's storage/pilots paragraph.
* 2026-11-14: long report, Milestone 2: 'Budgets for the final submission' merged into 'Training budget' (owner). One paragraph covers the 12 runs (evaluated at 1 and 4 h; six 10% done), the active-GPU-time clock and why, allocated GPU time, and the core-study total (Table 3).
* 2026-11-14: long report, Milestone 3 Rollouts: one-hour paragraph added (owner); the existing text now says 'After four hours CNextU-Net is the most stable'. At 1 h TFNO is most stable: 60% of rollouts below VRMSE 1 against 34% (CNextU-Net 0.345, AViT 0.335), and it stays ahead of persistence from developed flow for 21 steps (CNextU-Net 14, AViT 12). After 30 steps none beats persistence (TFNO 0.84, AViT 1.05, CNextU-Net 1.07, persistence 0.70). CNextU-Net gains most from 1 to 4 h (1.07 to 0.47). All recomputed from the 4 h runs' rollout_1h/4h outputs and persistence.
* 2026-11-14: long report, Milestone 3: 'Test evaluation', 'Rollouts' and 'Field-wise error' rewritten with inline-labelled findings (a), (b), ... (owner). Test evaluation (a-e): phases separate the models; seed spread; released vs ours; persistence at onset vs developed; and a new 1-hour finding (AViT lowest all-window 0.394, CNextU-Net lowest developed 0.081, CNextU-Net seed spread ±0.176). Rollouts (a-d): CNextU-Net at 4 h; AViT degrades; TFNO at 1 h; CNextU-Net's gain. Field-wise (a-d). Minor details dropped: AViT's 0.80/0.65, 'also on pressure', 'level on w and p'.
* 2026-11-14: long report, Milestone 3: the (a)/(b) labels were removed again (owner did not like them). 'Test evaluation', 'Rollouts' and 'Field-wise error' were rewritten as plain prose that is easier to follow: a lead sentence, then the findings grouped. Rollouts is in three short paragraphs (why rollouts differ, four hours, one hour). All findings were kept, and three details the labelled version had dropped were restored: AViT's 0.80 / 0.65, 'CNextU-Net and AViT also on pressure', and AViT 'level on vertical velocity and pressure'.
* 2026-11-14: long report, Milestone 3 'Physical fidelity': the three model bullets turned into one paragraph after the definition (owner), opening with 'All three models put too much energy at the finest scales, but they differ at larger scales'. Same numbers; the MSE explanation and the caution close it.
* 2026-11-14: long report, Findings section: the bullet list after the choice table was removed (owner); Accuracy, Training time and Cost repeated Milestone 3. Kept as two short paragraphs at the end, because Milestone 3 lacks them: 'Rayleigh number and heat transport' (pointing to the Additional Analysis appendix) and 'Caveats' (10% data and these configurations; seeds share one subset; fp32 favours TFNO; learning rate at the top of the grid). The owner's stray '\label{tab:choice}' in the removed lead-in went with it.
* 2026-11-14: long report, Milestone 3 trimmed to core findings (owner).
  * Rollouts: one paragraph. Dropped AViT's 0.80 / 0.65, the 5.4 from frame 20, the 21 / 14 / 12 steps ahead of persistence, the 1-hour 30-step values and the 'CNextU-Net gains most' sentence.
  * Field-wise: dropped the onset velocity values, 'also on pressure', AViT 'level on w and p', and the 1-hour sentence.
  * Accuracy against cost: dropped 'every run had 4 h', CNextU-Net's 61 GB note, per-frame times, the 1.2x / 1.8x ratios, the 0.47 vs 0.52 trade, and the solver sentence.
  * Physical fidelity: finest-scale excess for all three in one sentence, with the MSE explanation; then per-model differences at larger scales. AViT's 0.97-1.34 and 0.55-21 ranges dropped.
  * 21 pages.
* 2026-11-14: long report, Section 6.1 baseline question is now solver-only (owner): 'Add a numerical-solver baseline', ending 'Should we add this solver baseline to the final report?'. The cheap baselines (linear extrapolation, climatology, DMD) were removed there and in the Revised Plan's Baselines bullet; the now-uncited Schmid 2010 DMD reference is commented out.
* 2026-11-14: long report, Section 6.1: the 'additional physics checks' question was removed (owner). The intro now reads 'Four questions are open for the final submission, each with the context needed to answer it.' (no remaining question has a default).
* 2026-11-14: long report, Section 6.1 question 1 (one-step reporting) also asks whether reporting onset and developed convection separately is a good approach (owner). Context added: the cut is frame 50 for every regime, although convection starts later at low Ra.
* 2026-11-14: long report, Section 6.1: the one-step question was split in two (owner). Question 1 (q:split) asks whether reporting onset and developed separately is good, with the frame-50 cut. Question 2 (q:onestep) asks whether to keep both the split and the all-window mean or lead with one, with the reversal example. Intro now says five questions.
* 2026-11-14: long report: the Issues subsection (intro, tab:issues, fig:time) moved to a new Appendix F 'Known Issues' (app:issues), after Resource Accounting (owner); Additional Analysis is now G. Not titled 'Accepted issues', since two of the three rows are still Open. Section 6 is now 'Decisions for the Final Submission' (label sec:decisions; no subsections), and its intro points to Appendix F for issues that need no decision. 20 pages.
* 2026-11-14: long report, Revised Plan 'Pipeline check' bullet now ends by pointing to Section 6, question 5 (full-length TFNO): whether a working full-data TFNO reference is trained depends on it (owner).
* 2026-11-14: long report, Revised Plan now opens with 'Plan for the final report', the full plan from the abstract (owner): core study (12 runs, shared recipe, 1 and 4 h; six 10% done), evaluation, expected outcome (accuracy-cost and data-scaling curves, physical fidelity, negative results), the extensions in priority order, and the backup plan. Then 'Changes since the abstract' (the existing bullets). The 'Core resource estimate' bullet was shortened so the section fits on one page. The question list in the Evaluation bullet was put in order (1, 2 and 3), with its grammar fixed. 20 pages.
* 2026-11-14: long report, no page number on page 1 (\thispagestyle{empty} after \begin{document}; owner). Numbering continues from 2 on page 2.
* 2026-11-14: long report, page numbering starts at 1 on the second page (owner): \pagenumbering{gobble} on the title page, \pagenumbering{arabic} after the \newpage before Setup. The title page is unnumbered, Setup is page 1, and the contents list follows (Revised Plan 11, Additional Analysis 18); no duplicate-anchor warnings.
* 2026-11-15: long report, Appendix C (metric details): 'Reported VRMSE' and 'Scoring with physical-field VRMSE' merged into one simpler account, 'Physical-field VRMSE and the paper protocol' (owner): the two variants share the formula and differ only in units; rescaling cancels except for epsilon; then why the paper's all-window mean is onset-dominated (96%), the AViT-vs-CNextU-Net reversal (0.298 vs 0.349; 0.075 vs 0.050 developed), and that the physical-field VRMSE only reduces the effect (87%). `tab:units` gains two velocity rows for the released CNextU-Net (u / w, frames 0-9: 2.84 / 3.42 physical, 12.49 / 15.17 paper; developed: 0.030 / 0.034 both), recomputed from its study evaluation. Still 20 pages.
* 2026-11-15: long report, Appendix C 'Physical-field VRMSE and the paper protocol' shortened from 16 to 11 lines (owner); same facts and numbers.
* 2026-11-15: long report, Setup 'Additional Measures' ends with a sentence on the two further analyses in Appendix G (error by Rayleigh number, heat transport / Nusselt number), being considered for the final report (owner).
* 2026-11-15: long report, Revised Plan: ConvLSTM removed from the extensions (now noise robustness, a third seed, 30% data) and listed under 'Changes since the abstract' as dropped, since there is not expected to be enough time to add another model (owner).
* 2026-11-15: long report, Revised Plan: the third seed and the 30% data fraction also dropped (owner). Plan now keeps one extension, input-noise robustness (evaluation only); the owner's 'Additional model dropped' bullet in 'Changes since the abstract' became 'Extensions dropped' (third seed, 30% data, ConvLSTM; not enough resources).
* 2026-11-15: long report, Appendix F time table (`tab:time`) now spans the full line width like the recipe table (owner): `tabularx` with a flexible label column and three centred 2.3 cm number columns. Still 20 pages.
* 2026-11-15: long report, issues table (`tab:issues`, Encountered Issues appendix): Status column removed (owner); Issue column widened; caption now 'Issues met so far and their effect.'; the intro's 'and how we handle them' dropped to match. The removed status text (node-local staging before the 100% runs, about a day of queue slack, fp32 accepted as a caveat) is not elsewhere in the main text.
* 2026-11-15: long report, Section 6 question 'Way to report the one-step error' now says plainly how the paper's number and ours differ (owner): the paper gives one all-window mean on rescaled fields; we compute the same VRMSE on the stored fields (onset weighs less; Appendix C) and report it over all windows and for onset and developed convection separately, with the paper's number wherever we compare with the paper.
* 2026-11-15: long report, Section 6 question 2 (`q:onestep`) rewritten as 'Physical-field or paper-protocol VRMSE' (owner): the paper scores rescaled fields, ours the stored fields; the two differ only through epsilon (16-45 times smaller relative to rescaled fields), so onset scores explode under the paper protocol (2.51 vs 0.77, 96% vs 87% onset share), developed convection agrees, and the AViT/CNextU-Net order reverses (0.298 vs 0.349; 1.5x in developed). Asks whether the main results should use the physical-field VRMSE and the paper protocol only to compare with the paper. Question 1 (onset/developed split) unchanged. Trimmed to nine lines so Table 9 stays on the Section 6 page; still 20 pages.
* 2026-11-15: long report, Section 6: new question 5 (`q:physics`), 'Checking the physics of the predictions' (owner): the Nusselt number is our physics check besides the spectrum and ranks models differently from VRMSE (TFNO closest over 30 steps, AViT too little heat); further checks (divergence-free velocity, fixed wall temperatures and zero wall velocity) need only a re-evaluation of the 10% runs (about 4 GPU-hours). Asks whether Nu is a good measure and whether to add other physical constraints. With the rollout-training question commented out by the owner, the intro's 'Five questions' is correct again. Table 9 now sits at the top of the Revised Plan page; still 20 pages.
* 2026-11-15: long report, Section 6 question 5 (`q:physics`) reworded to separate the two kinds of physics check (owner): the Nusselt number compares a physical quantity with the truth (accuracy), while divergence-free velocity and the wall conditions would test physical consistency without the truth. Asks whether Nu is a good measure of physical fidelity and whether to add such consistency checks. Still 20 pages.
* 2026-11-15: long report, Section 6 question 5 (`q:physics`) simplified to 'Physics checks' (owner): besides VRMSE, the heat transport (Nusselt number) checks which model is closest to the actual physics and ranks them differently (TFNO closest over 30 steps, CNextU-Net lower VRMSE); asks whether this makes sense and which further physics checks to add. The candidate checks (divergence, wall conditions) and the cost estimate were removed. Still 20 pages.
* 2026-11-15: long report, Section 6 question 5 closing sentence made more formal (owner): 'Is the Nusselt number an appropriate measure of physical fidelity for this comparison, and which further physical diagnostics, if any, should the final report include?'
* 2026-11-15: long report, Section 6 question 3 (`q:split`) closing sentence made more formal (owner): 'Is reporting the two phases separately, with a single cut at frame 50, appropriate for the final report, or should the cut depend on the Rayleigh number?'
* 2026-11-21: professors' answers to the mid-project report's five questions (D28): bounded solver baseline (2–3
  regimes, coarse grids, match CNextU-Net, compare cost); Nusselt per Rayleigh number as time-averaged Nu over the
  rollout against the truth; no full-length TFNO; onset cut per trajectory from the kinetic energy, frame 50 as a
  check; physical-field VRMSE as the main metric. Plan for the final submission (due 2026-12-11) written in
  `docs/final_plan.md`: work packages WP0–WP8, timeline, compute and the owner's open decisions (section 6). Before
  the 100% runs: commit the pending work, keep `reports/` by-products out of the HPC3 tree (dirty-tree check),
  add read retries, and check whether the A100 nodes' local disk can hold the training split.
* 2026-11-21 (later): owner's answers (D29). The 100% runs go to the paid partition with the class account; the
  24 h replication is dropped; the onset and solver designs are confirmed; correlation is on where it costs
  nothing; noise robustness is included (evaluation only); the report format is decided later, and for now
  results are saved. New: uncertainty quantification following Lecture 17 (D30, `docs/final_plan.md` WP9). It
  has two parts: a 5-member CNextU-Net deep ensemble with a variance output (β-NLL, 1 h, 10% and 100%), and
  conformal intervals and seed-pair spread for all three families. Open: the GPU nodes' local disk size
  (`sinfo`, owner), and approval of the UQ and noise GPU cost (~1,300–1,950 SU of the ~3,700–4,700 still to
  spend).
* 2026-11-21 (evening): owner approved the GPU cost of noise robustness and UQ (WP8, WP9) and gave the go-ahead for
  push 1. `sinfo`: the four A100 nodes have 1.83 TB of local disk each, so the 100% runs copy the training split
  there (D29, closes D23's open item). Push 1 code:
  * `PersistentWellDataset` retries storage errors (8 retries, back-off 10 s up to 300 s, about 20 min in all).
  * `rbbench stage-data` copies the split to node-local disk. Other entries are symlinked, sizes are checked
    against the download record, and samples are identical (tested).
  * `cluster/run_with_restarts.sh` restarts a crashed run inside the allocation, at most twice. It forwards
    USR1/TERM and deletes the copy at exit. `train_a100.sbatch` execs into it, and `STAGE_DATA=1` turns the copy on.
  * `rbbench onset-frames` and `onset_cpu.sbatch` (WP4).
  * The solver's bounded design is now the default (`--design bounded`, six grids, 15 tasks per grid; WP6).
  * The LaTeX by-products are ignored.
  * The submitted check-in PDF is committed as `reports/project_check_in.pdf`, replacing `midproject.pdf`.
  * Tests: 172 pass and smoke passes. The core manifest regenerates identically (run ids and hashes). The
    commands to submit are in `cluster/README.md` section 10.
* 2026-11-21 (night): the owner submitted push 1's jobs: the six 100% runs (paid, `STAGE_DATA=1`), onset frames and
  the Dedalus setup (free). No logs yet; they are still queued. WP9 code written for push 2 (D30):
  * the variance output (`GaussianOutput`) and `train.beta_nll_loss` behind `train.loss: beta_nll`
    (`configs/experiments/uq.yaml`);
  * manifests `tasks/uq.jsonl` (10 rows) and `tasks/train_1h_f100.jsonl` (2 rows);
  * `rbbench eval-uq` / `rbbench.uq`, with exact per-window statistics, sampled cells for conformal and PIT, and
    per-member VRMSE for noise robustness;
  * `tasks/uq_ensembles.json` (11 ensembles) and `cluster/slurm/uq_eval_a100.sbatch`.
  Tests: 182 pass, including CRPS against numerical integration and a β-NLL training run; smoke passes;
  `tasks/train.jsonl` regenerates byte for byte. Committed, not pushed: push 2 waits until the 100% training array
  has left the queue (`cluster/README.md` section 11).
* 2026-11-21 (evening): push 1's jobs ran.
  * Onset (59905411) and the Dedalus setup with its self-test (59905412) passed.
  * 100% training (array 59905410): task 2 (CNextU-Net s0) completed. The copy to local disk took 4.4 min, data
    waits were 9 s in 4 h of training, and short-validation VRMSE at 4 h was 0.168.
  * Tasks 3, 6, 7, 10 and 11 refused to start: the tree was dirty. The Dedalus setup had written
    `env/hpc3-dedalus-conda.yml` into the repository at 16:43, after task 2 started. About 50 SU were lost and
    no training.
  * Fix: the snapshot is pulled and committed. Rule: no setup job that writes into the repository while training
    tasks can still start.
  * The tasks are resubmitted at the new commit (with push 2's code; the MSE training path is unchanged, and so
    are the run ids).
  * Onset on validation (fraction 0.5): frames 47–95, median 67, in every trajectory. The Ra dependence is weak
    (medians 63–72).
* 2026-11-21 (night): status check from the Mac (logs and run folders through `hpc3-xfer`, 19:20 PST).
  * 100% array 59907862: row 3 (CNextU-Net s1) trains on hpc3-gpu-l54-03 from the local copy (7.8 min). At 1 h:
    3,000 steps, 4.3 s of data waits. Rows 6, 7, 10 and 11 have not started. The UQ evaluation, the UQ training
    and the row-2 evaluation have no logs or outputs yet.
  * Solver (arrays 59907918-23, free): 75 of 90 tasks finished. All 30 rollouts finished at 512 x 128, 384 x 96,
    256 x 64 and 128 x 32. At 64 x 16, 3 Ra = 1e10 rollouts diverged; that is a result, not a failure. 15 tasks
    (192 x 48 tasks 1-12, 64 x 16 tasks 7-9) failed in `MPI_Init` on free nodes with a qedr RoCE card.
    `solver_cpu.sbatch` now sets `UCX_TLS=self,sm,tcp` (committed, not pushed). Resubmit with the variable set
    at submission. Cost per grid is in `docs/report_notes.md` section 8.
* 2026-11-21 (night): owner rule: class account only, no free partitions (rule 9, D31). Every Slurm script now
  defaults to `-p gpu -A eecs195221_class_gpu`; CPU-only scripts also request one GPU, which sits idle.
  `solver_cpu.sbatch` runs one grid per 8-core job (15 rollouts side by side, `--array=0-5` over the grids)
  instead of one core per array task. Each rollout records `concurrent_rollouts`. `visualize_cpu.sbatch` runs
  its models on the GPU. The 15 failed solver tasks wait for this script (next push): `sbatch --array=3,5
  cluster/slurm/solver_cpu.sbatch`. The free-partition results so far are kept (D31). Committed, not pushed.
* 2026-11-21 (night): onset fraction 0.1 (owner; D29, WP4).
  * `rbbench.onset` has `PRIMARY_FRACTION = 0.1` and fractions 0.1 / 0.25 / 0.5 / 0.75.
    `onset-frames --from-ke` recomputes the tables from the stored KE series without reading data. The frozen
    `tasks/onset_{valid,test}.json` are committed.
  * `aggregate` splits one-step windows at each trajectory's t_on (`--onset-table`, default
    `tasks/onset_test.json`) and keeps the frame-50 split as `..._frame50`.
  * Test t_on(0.1) is 41–78, so rollout starts 20 / 80 / 140 fall cleanly in onset / developed / developed.
  * 10% results: onset means drop 4–5%, developed means move at most 3%, and no ranking changes
    (`docs/report_notes.md` section 9).
  * Queue at 19:30 (owner's `squeue`): 100% rows 6, 7, 10, 11 pending (Resources); UQ training 59907938-40, the
    row-2 evaluation 59907942 and the persistence UQ evaluation 59907864 pending (Priority); row 3 running.
    No push until every training task has started.
* 2026-11-22: cluster check from the Mac (logs and outputs pulled through `hpc3-xfer`, 09:57 PST).
  * Every job that started completed:
    * 100% rows 3, 6, 7 and 11 (4 h each). Row 6 hit a `/pub` `Errno 121` while saving a checkpoint; the in-job
      restart resumed it from step 4,322, losing ~25 min.
    * The 12 UQ / 1 h training runs (59907938-40).
    * The row-2 test evaluation (59907942_2: cohort hash matched, physics audit passed).
  * **Row 10 (AViT 100% s0) and the persistence UQ evaluation (59907864_6) failed at launch**. `sacct` gives
    `FAILED 0:53` at 00:08:36 PST, within 1 s: Slurm could not open their output files during the `/pub` outage.
    There is no log. To be resubmitted. `squeue` is empty.
  * `/pub` write stalls of 10–22 min hit every job at once. The 100% runs lost them in checkpoint saves (up to 22%
    of wall time), since node-local data does not cover writes.
  * CNextU-Net 100% s0 on test (4 h): developed 0.0486 vs 0.0505 at 10%, with the same rollouts. At 1 h, 0.481 vs
    0.60-0.85 over all windows.
  * Cost about 40.6 GPU-h, ~1,620 SU (logs; `sacct` pending).
  * Details in `docs/report_notes.md` section 10.
  * With the queue empty, 620fd64 was pushed after pytest (184 passed) and smoke. On HPC3 `main` is 620fd64, and
    a dry run finds nothing to change. It carries the onset 0.1 work, the class-only Slurm defaults and the packed
    solver script. To submit: row 10, the persistence UQ evaluation, solver grids 3 and 5, and the evaluations
    of rows 3, 6, 7 and 11. No push until they have started.
* 2026-11-22 (10:40 PST): the owner submitted push 620fd64's jobs.
  * Row 10 (59920838) is pending, expected to start 17:49 PST.
  * The persistence UQ evaluation (59920839) and the evaluations of rows 3, 6, 7 and 11 (59920842) are pending,
    expected ~06:00 PST on 11-23.
  * The solver rerun (59920840, grids 192 x 48 and 64 x 16, class partition) finished in 4 min. All 90 bounded
    rollouts are done: 87 finished, 3 diverged at 64 x 16. Timings vary up to ~1.4x with the CPU and the number of
    rollouts side by side (`docs/report_notes.md` section 8).
  * Next: `solver_score_cpu.sbatch`. No push while row 10 is queued.
* 2026-11-22 (16:50 PST): cluster check from the Mac (outputs and logs pulled through `hpc3-xfer`). Every job
  submitted at 10:40 completed, with no tracebacks or non-finite losses, and the cohort hash and physics audit pass
  in every record.
  * Row 10 (AViT 100% s0) trained its full 4 h in one attempt, with short validation 0.142 at 4 h. Checkpoint
    saves took 17% of its 5.96 h wall time (`/pub` write stalls). All 12 core runs are now trained.
  * The evaluations of rows 3, 6, 7 and 11 and the persistence UQ evaluation (valid and test) are complete, and the
    solver scoring (59921126) covers all six grids. 64 x 16 has a step-30 mean of inf from its 3 diverged rollouts.
  * Still to submit: the evaluation of row 10, then the UQ evaluations 0-5 and 7-10 (every member run is trained
    now). Details in `docs/report_notes.md` sections 8 and 10.
* 2026-11-22 (19:40 PST): the owner submitted the row-10 evaluation (59939380) and the UQ evaluations 59939381
  (0-5) and 59939382 (7-10). The pull reused the SSH master, which the owner reopened with `ssh -fN hpc3-xfer`
  after its 8 h expiry.
  * Complete and checked: the row-10 evaluation, so all 12 core runs are evaluated at 1 h and 4 h. Also UQ
    indices 0, 5 and 7-10 on valid and test, with the cohort hash, member checkpoints and finite summaries checked.
  * UQ indices 1-4 failed at launch: `sacct` gives `FAILED 0:53` at 17:43:09, elapsed 0 s, no log. This is the
    same `/pub` launch failure as at 00:08. Resubmit `--array=1-4`. After a submission, check `sacct` for `0:53`.
* 2026-11-23: the resubmitted UQ indices 1-4 (59946048) completed. All 22 UQ passes (11 ensembles × valid, test)
  are checked: cohort, member checkpoints, 175 trajectories, finite summaries. Every GPU job of
  `docs/final_plan.md` has now run. Next is Mac work: aggregate both fractions (WP3), Nu per Ra (WP5), solver grid
  matching (WP6), the noise and UQ analysis (WP8, WP9; analysis code not written yet) and the results package (WP7).
  The final costs need a `sacct` pulled into `outputs/sacct_skose.txt`.
* 2026-11-23: `sacct` pulled (owner): from 11-21 on, 2,572 SU and 64.3 GPU-hours paid; 5,109 SU paid in all
  (`docs/report_notes.md` section 10).
* 2026-11-23: flow snapshots of the 100% models for the final report (owner).
  * The snapshot files were named only by trajectory and start, so a 100% run would have overwritten the 10% files
    on HPC3 and, after a pull, on the Mac.
  * `rbbench.visuals` now names them `rollout_<file>__<index>__s<start>__f<fraction>_<label>_s<seed>.npz`.
    `findings.py` and `report_figures.py` read them through `snapshot_files`, which labels each file from its
    stored metadata, so the mid-project report's 10% files (old names) still work. A duplicate under both names is
    listed once.
  * The 10% figures now carry the suffix too (`fig_snapshots_buoyancy_<rollout>__f010_4h_s0`); the old PDFs stay in
    `reports/figures/`.
  * Job: `sbatch --export=ALL,VIS_ARGS="--fraction 1.0" cluster/slurm/visualize_cpu.sbatch` (`cluster/README.md`
    section 8).
  * Tests: `tests/test_visuals.py`. 188 pass and smoke passes.
  * Job 59959731 ran correctly (pulled 2026-11-23). Two 100% files sit beside the 10% ones; the runs and shapes
    are right, values are finite and the truth is identical. At Ra = 1e8 every model keeps its 10% failure mode
    (`docs/report_notes.md` section 10).
* 2026-11-23: WP3, 10% against 100% data. `rbbench aggregate` found all 24 evaluations (mid-project tables kept in
  `outputs/archive/midproject_2026-11-11/`). `scripts/findings.py` writes `fraction_comparison.csv`; results and
  their reading are in `docs/report_notes.md` section 11.
  * At 4 h, more data helps CNextU-Net and TFNO by ~3% in developed flow and AViT by 16.5%; rollouts do not
    improve.
  * 1 h → 4 h gives −35% for CNextU-Net.
  * Our 100% CNextU-Net is 1.28× the released model in developed flow, better at onset and over rollouts.
  * TFNO at 100% after 1 h has unstable rollouts (unexplained).
  * Fix: the figure helpers pooled 10% and 100% runs as seeds. `evaluated_runs(fraction=)`, per-fraction figures
    (`_f010` / `_f100`), report figures held at 10%, `sacct` purposes per fraction and manifest, and UQ / 1 h
    manifests in the run table. `tests/test_findings_fractions.py`.
  * Report figures with both fractions, and the per-trajectory onset split in `report_figures`, are left for WP7.
* 2026-11-23: WP5, heat transport per Rayleigh number (D28). The rollout-averaged volume Nu (frames 80 and 140),
  predicted against true, per Ra. `scripts/findings.py` writes `nusselt_rollouts.csv`, `nusselt_by_rayleigh.csv`
  and `nusselt_by_rayleigh_{1h,4h}_test`; tests in `tests/test_findings_nusselt.py`.
  * At 4 h, TFNO is closest (|error| 20–21%). AViT carries too little heat (−17%, −40% at Ra 1e10). CNextU-Net is
    unbiased to Ra 1e9 but scattered (|error| 49%). Data barely changes any of them.
  * The released CNextU-Net carries 2× the true heat (+108%): right at steps 1–3, then drifting to +200% by step 30.
  * Caveat: the true 30-step average is not stationary (bottom wall > volume > top). Details in
    `docs/report_notes.md` section 12.
* 2026-11-23: WP6, solver grid matching (rule of D29). `scripts/findings.py` writes `solver_comparison.csv`,
  `solver_matching.csv` and `solver_matching_4h_test`, replacing the two 35-regime-era solver figures. Tests in
  `tests/test_findings_solver.py`.
  * Against CNextU-Net 100% / 4 h:
    * Ra 1e6 → 128 × 32 (16 s per rollout, 320× more accurate at step 30);
    * Ra 1e8 → 256 × 64 (115 s);
    * Ra 1e10 → none.
  * Break-even with training: ~86,000 and ~6,200 rollouts.
  * Finding: the data generator (`RudyMorel/the-well-rbc-sf`) used CFL safety 0.0039; our solver (D25) uses the
    Dedalus example's 0.5, so steps are up to 128× larger.
    * At Ra 1e10 the restart piles up small-scale energy (9× at step 1), so the Ra 1e10 "no match" may come from
      our time step.
    * Correction noted under D25 and in `solver_dedalus.py`.
    * Options (a) report as is, (b) a ~200 SU diagnostic, (c) a ~450 SU rerun at safety 0.05.
    * Owner: (a), no rerun. Ra 1e10 is reported with the time step as a limitation (D25 correction).
* 2026-11-23: WP8 and WP9 analysis from the existing `eval-uq` outputs (no GPU time).
  * Code: `rbbench.uq_analysis` (statistics, tested on synthetic data in `tests/test_uq_analysis.py`) and
    `scripts/uq_findings.py` (called by `findings.py`; writes `outputs/findings/uq/`). Results in
    `docs/report_notes.md` section 14.
  * β-NLL ensembles: CRPS 26–32% below an MSE model's MAE at the same accuracy. Slightly too wide at one step
    (90% → 0.96), too narrow along rollouts (0.73 at step 10; the aleatoric part shrinks, the epistemic part
    dominates from step ~4). No data effect at 1 h.
  * Seed pairs are under-dispersed (spread-skill 0.41–0.70) despite flat rank histograms; more data makes the seeds
    agree (AViT −71%).
  * Conformal coverage holds on test (0.90). Kept from step 1, a constant interval collapses along rollouts while a
    spread-scaled one stays at 0.87–0.94. Ra 1e10 under-covers unless recalibrated on Ra 1e10.
  * Noise: CNextU-Net is the most robust (×1.47 at σ 0.2); AViT the most fragile (×4.3 at 100%, worse than at 10%
    from σ 0.05).
    * Details in `docs/report_notes.md` section 13.

* 2026-11-23: WP7, results package (`docs/report_notes.md` section 15).
  * `scripts/final_figures.py` draws the final-report figures into `reports/figures/final/`:
    * both fractions in every figure (solid / filled = 100%, dashed / open = 10%), onset split per trajectory;
    * new: data scaling, solver, uncertainty, noise, and 10% vs 100% snapshots;
    * redrawn: accuracy against cost, test error by window, rollouts at 1 h and 4 h, Rayleigh number (signed Nu
      error), GPU time for all 12 runs, training curves per fraction, spectra at 100%.
    * The released CNextU-Net comes from its study evaluation (the eval-released tables have no rollouts).
    * Checked: the figures' developed means equal `fraction_comparison.csv` for all 24 evaluations.
    * `report_figures.py` is unchanged for the mid-project figures; `sync_figures.sh` runs both scripts.
  * Section 15 adds the figure index, cost per run at both fractions (100% runs held 4.5–5.8 h against 5.6–11.6 h
    at 10%), inference cost, billed compute for the project (146.3 GPU-h, 5,109 SU), and the "which model when"
    table updated with the 100% runs, noise, UQ, Nu and the solver.
  * Final `sacct` pulled (owner): 146.4 GPU-hours (128.0 paid) and 5,111 SU for the whole project.
  * Tests: `tests/test_final_figures.py`. 206 pass and smoke passes.
* 2026-11-23: final `sacct` (146.4 GPU-h, 5,111 SU) and push to GitHub (owner's OK; 5054808). Owner: the final report
  follows the mid-project template, no page limit, all extensions in the main text for now. Draft
  `reports/final.tex` written from `docs/report_notes.md` sections 11–15 and the figures in `reports/figures/final/`
  (27 pages; `docs/report_notes.md` section 15).
* 2026-11-23: plan audit against `docs/final_plan.md` and the professors' answers (owner: "go ahead" on the gaps).
  Every GPU job and main deliverable was done; five analysis items were missing. All were completed on the Mac from
  existing outputs (`docs/report_notes.md` section 16):
  * WP4: error aligned at each trajectory's onset (`fig_onset_aligned`). The onset error ends 9–22 frames before
    t_on at every Ra (frames 26–59 from frame 0). Every model beats persistence from 17–23 frames before t_on. A second
    rise follows onset.
  * WP5: predicted-vs-true Nu per Ra (`fig_nusselt`), the 1 h rows and the truth's spread in Table 7. The true
    30-step average moves a median 15% between starts 80 and 140. The draft's "TFNO and AViT within ±30% after
    one hour" was corrected: per Ra they reach +60% / −62%, |error| 35–91%.
  * WP6: the released CNextU-Net's solver matches (128 × 32, 192 × 48, none) in the text.
  * WP9 (`rbbench.uq_analysis` `predicted_std`, `reliability`, `window_coverage`; five new tables in
    `scripts/uq_findings.py`; `fig_uq_reliability`, `tab:uqcond`):
    * Reliability: the ensemble's predicted std spans ~50× in error, too wide in calm regions and too narrow along
      rollouts.
    * Coverage per window and by Ra: with constant width a fifth of the windows are covered below 0.8, and coverage
      runs from 0.99 at Ra 1e6 to 0.76 at 1e10; spread scaling brings that to 1–4% and 0.93 → 0.84.
    * CRPS per field: 24–29% below the point forecast one step ahead.
    * Variance parts: 85–95% aleatoric at every Ra.
  * Professors' answer 5: the mid-project Table 9 (`tab:headline`) is in the final report's Methods, with the
    per-trajectory split at both fractions.
  * Report: 30 pages, no overfull lines. 211 tests pass, smoke passes. Gate E's rerun-hash check is still open.
* 2026-11-23: Gate E passed and the gate table brought up to date (owner). `tests/test_committed_subsets.py` reruns the
  subset selection from the committed split manifest (no data needed). It reproduces S10, S30 and S100 exactly (ids and
  `ids_sha256`), checks nesting, 4/12/40 per regime and no overlap with valid/test, and that all 41 task-manifest rows
  point at the committed subset files by hash. Gates R (dropped, D29), H, I and J updated.
* 2026-11-23: README rewritten for the final state (study as run, findings, reproduction steps, commands, layout).
  Consistency pass of `reports/final.tex`: every table recomputed from `outputs/` matches. Conclusion and title-page
  finding 2 corrected where they overclaimed. The seed pairs' width cost of spread-scaled conformal intervals
  (1.4–2.5×) was added. 30 pages, no overfull lines or undefined references (`docs/report_notes.md` section 15).
* 2026-11-23: correlation (D27) reported in a new Appendix D of `reports/final.tex` (owner). It covers both fractions at
  4 h and persistence, from the uncertainty pass; no GPU time. `scripts/uq_findings.py` writes
  `uq_correlation{,_time}.csv` and `final_figures.correlation` draws `fig_correlation`.
  * Same ranking as VRMSE, since every model keeps about the true variance (VRMSE² ≈ 2(1 − r)).
  * CNextU-Net stays above r = 0.8 through step 30. AViT drops below 0.8 at step 14–15 and ends below persistence.
  * In onset the models get the velocity pattern wrong from step 1.
  * One main-text pointer each in Rollouts and Additional measures. Report 31 pages; appendices now A–G.
* 2026-11-23: final check against the plan and the professors' answers. Two report gaps were closed: the PIT result is
  now stated in Section 8 (hump-shaped one step ahead, 4% in the outer 5% tails; U-shaped by step 10, 29–30%), and
  Section 1 now says no full-length TFNO was retrained (professors' answer 3). Every planned item and every answer is
  in `reports/final.tex` (31 pages).
* 2026-11-24: two-column version of the final report (owner), in ACL conference style: `reports/final_acl.tex`, with
  `acl.sty` and `acl_natbib.bst` copied unchanged from acl-org/acl-style-files and the references in `final_acl.bib`.
  * The text, tables and numbers are the same as `final.tex`, which is unchanged.
  * Changes for the format:
    * the title page became a title block and abstract, without the contents list;
    * the VRMSE display is split over two lines;
    * five citations were reworded so their parentheses do not nest.
  * Figures were not redrawn: they span both columns at the text width, apart from the data-loader plot.
  * Two tables fit one column; the other 20 span both.
  * 26 pages, no overfull lines (`docs/report_notes.md` section 15).
  * BibTeX by-products (`*.blg`, `*.bbl`) added to `.gitignore`.
* 2026-11-24: `reports/final_acl.tex` is the final report (owner). The one-column `final.tex` and `final.pdf` moved to
  `reports/deprecated/`, unchanged (its figure paths no longer resolve there; the PDF is the last full build). README
  and `docs/final_plan.md` point at the ACL version. The 25 files for Overleaf are listed in `docs/report_notes.md`
  section 15.
* 2026-11-24: `reports/final_acl.tex` retitled (owner: the abstract's title was too generic): "Data–Compute Trade-offs in
  Neural Forecasting of Rayleigh–Bénard Convection: Convolutional, Spectral and Attention Models Compared", broken by
  hand over two lines. The README heading and the abstract keep the original title.
* 2026-11-24: `reports/final_acl.tex` float layout (owner: too much white space from the full-width figures). Float-only
  pages had their floats at the top and 16–28% blank below them (pages 4, 7, 10, 12, 13). `\floatpagefraction` and
  `\dblfloatpagefraction` raised from 0.7 to 0.9 (`\topfraction`, `\dbltopfraction` 0.85 → 0.9): float groups under 90%
  of a page now go to the top of a text page. No blank bands remain except the end of the last page; 27 → 26 pages; floats
  still land a mean ~2 pages after their first mention (1.9 before, 2.0 after; measured from the .aux).
* 2026-11-24: `reports/final_acl.tex`, fewer floats in Section 4 (owner: "do your recommendation"). Five secondary floats
  moved to a new Appendix E "Additional Results" (onset-aligned error, field-wise table, spectra, Ra = 1e10 snapshots,
  Nu predicted vs true); their paragraphs and numbers stay in Section 4 and cite "Appendix Fig./Table". Six Section 4
  floats are now defined earlier in the source so they can reach the page that discusses them. Main-body floats land a
  mean 1.6 pages after their first mention (2.5 before). 26 pages, appendices A–H, clean build
  (`docs/report_notes.md` section 15).
* 2026-11-24: owner question on AViT's fractured predictions. Found an upstream bug: The Well's 2-D
  `AxialAttentionBlock` (e63dec8, unchanged on master) attends across heads instead of along x in its second pass, so
  every block mixes tokens only along y and each 16-px x-strip is predicted from itself. Our use matches upstream
  (compare_upstream, adapter, eval mode). Seams in our predictions run only across x-strip boundaries (2.4–3.2× at
  step 1, 6–13× at step 30); one-step error is 1.35–1.87× higher at strip edges. A two-line fix (same parameters) is
  checked but not applied; retraining the four AViT runs would cost ~26 GPU-h (~1,000–1,100 SU) and needs the owner.
  `docs/report_notes.md` section 17; `docs/architectures.md` corrected.
* 2026-11-24: owner chose option 3 for the AViT bug (D32): keep the four AViT runs as "AViT as released" and add
  `avit_fixed` (same model, sizes and recipe; `fix_axial_attention` sets the 2-D second pass to attend along x;
  refuses if upstream's permutations change). New: `configs/models/avit_fixed.yaml`, lr 1e-3 in `main.yaml`,
  `tasks/train_avit_fixed.jsonl` (4 rows), UQ ensembles 11–12 (entries 0–10 unchanged), `aggregate --tasks` takes
  several manifests, `visualize_rollouts.py --manifest` takes several, figure style "AViT (fixed)".
  `tasks/train.jsonl` regenerates byte for byte. `tests/test_avit_fix.py` (6 tests; random-vector perturbations,
  since a constant shift is removed by LayerNorm). Issue draft for the owner: `docs/upstream_issue_avit_axial.md`.
  Commands: `cluster/README.md` section 12.
* 2026-11-24: `bbed250` pushed to HPC3 (checked: HPC3 `main` = bbed250, new files equal); the owner submits the jobs of
  `cluster/README.md` section 12. The owner opened the upstream issue: PolymathicAI/the_well #111. Final report
  (`reports/final_acl.tex`): new Appendix C on AViT's attention (`tab:avitseams`, the fix, issue #111), abstract finding
  (7), and mentions in Models, the model-table caption, the snapshot paragraph, the choice table, Limitations (g), the
  Conclusion and the issues table; the corrected AViT's results go into Appendix C when they arrive. 27 pages, clean.
  Correction: AViT's x-seam ratio at step 30 is 7.2–12.9 (the issue says 6–13).
* 2026-11-24 (21:15 PST): fixed-AViT jobs checked (pulled through `hpc3-xfer`). Only training task 2 (100% s0) ran and
  completed, and so did its evaluation. Tasks 0, 1 and 3 failed at launch (`sacct`: `FAILED 0:53` after 0–2 s, the
  `/pub` launch failure); the owner resubmitted them as array 60009171. With `afterany`, the evaluations 0, 1, 3 and UQ 11, 12 ran and stopped at once on "has not
  finished training". The 10% snapshots were drawn without the fixed AViT. First result: with the fix AViT is the best
  model at 100% / 4 h: developed one-step 0.042 vs CNextU-Net 0.049 and 0.064 as released; step-30 0.33 / 0.26 from
  frames 80 / 140 vs 0.52 / 0.40; 95% of rollouts below 1. One seed only (`docs/report_notes.md` section 17). The
  evaluations 0, 1, 3 (`aftercorr`), UQ 11, 12 and the 10% snapshots (`afterok`) wait on 60009171.
* 2026-11-25: all fixed-AViT jobs complete and pulled (array 60009171 rows 0, 1, 3 with no launch failure; their
  evaluations; UQ 11, 12 on valid and test; 10% snapshots with `avit_fixed`). Every record checked (cohort, physics
  audit, rollout and window counts, finite UQ). With the fix AViT is the best model in every cell but one, at both
  fractions and budgets (4 h developed one-step 0.045 / 0.043 vs CNextU-Net 0.051 / 0.049; step-30 from frame 80
  0.36 / 0.34 vs 0.53 / 0.52; 92–96% of rollouts below 1). Its data gain is 5%, not AViT-as-released's 16.5%. ~23.4 GPU-h
  of training; final `sacct` pending. Report, figures and aggregate tables not yet updated (owner decision on how far
  the fixed AViT enters the main text). `docs/report_notes.md` section 17.
* 2026-11-25: final `sacct` pulled (owner): 249 jobs, 172.5 GPU-hours (154.1 paid), 6,156 SU; the corrected AViT cost
  26.1 GPU-h, 1,045 SU. The pull had first overwritten the Mac's 11-23 `sacct` export with HPC3's 11-11 copy;
  `cluster/pull.sh` now uses `rsync --update`. Owner: the corrected AViT goes into the main text, AViT as released
  into Appendix C (D32). `findings_figures.CORE_MANIFESTS`, `final_figures.main_runs` / `use_main_style` and the new
  `fig_avit_fix`; `reports/final_acl.tex` rewritten wherever AViT appears (29 pages, clean build). With the fix AViT
  leads on accuracy, stability and heat transport; CNextU-Net is second and most robust to noise. 233 tests pass;
  smoke passes. `docs/report_notes.md` section 17.
* 2026-11-25: final check of `reports/final_acl.tex` against the abstract, the check-in's revised plan, the professors'
  five answers and `docs/final_plan.md`: every promised study is run and reported. One gap closed: Limitations (h) now
  says that of the abstract's extensions only noise robustness was run, and that the third seed, 30% data and ConvLSTM
  were dropped at the check-in. PDF rebuilt (28 pages, no overfull lines or undefined references). `docs/final_plan.md`
  status gains the corrected AViT and the final totals (172.5 GPU-h, 6,156 SU). 233 tests pass; smoke passes.
  Committed and pushed to GitHub (owner).
* 2026-11-30: upstream pull request for the AViT fix (owner): PolymathicAI/the_well#112, "Fixes #111", from the
  owner's fork (clone `~/Desktop/repositories/the_well`, branch `fix-avit-2d-axial-attention`). One-line
  permutation fix plus a regression test for 2-D and 3-D axial mixing; fails on master in 2-D, passes with the fix;
  ruff clean. `docs/report_notes.md` section 17.
* 2026-11-30: released checkpoints' snapshots for the final report's appendix (owner). `visualize_rollouts.py
  --released cnext_unet tfno` rolls out The Well's released CNextU-Net and TFNO, loaded as in the pipeline check
  (pinned revision and SHA-256; the released TFNO with the paper-era forward it was trained with, kept as it is), on
  the same two test trajectories and start as our snapshots, into `outputs/visuals/released_<file>__<index>__s<start>.npz`
  (`rbbench.visuals.released_snapshot_path`; the prefix keeps them out of our runs' snapshot sets).
  `final_figures.released_snapshots` draws `fig_released_snapshots_<rollout>`: buoyancy of the true flow and both
  released models at steps 1 / 12 / 30, and the one-step error |b̂ − b| of persistence and both, with each panel's
  VRMSE. Job: `sbatch --export=ALL,VIS_ARGS="--released cnext_unet tfno" cluster/slurm/visualize_cpu.sbatch`
  (`cluster/README.md` section 8). Tests: `tests/test_released_snapshots.py`. 236 pass; smoke passes.
* 2026-12-01: job 60191285 (released snapshots) completed and pulled; files checked (pins, paper-era TFNO forward,
  truth identical to our snapshots). `fig_released_snapshots_*` (Ra 1e8, 1e10) added to Appendix B of
  `reports/final_acl.tex` (retitled), with a paragraph and a pointer from Section 2; 30 pages, clean build.
  Released TFNO one step ahead ≈ persistence (buoyancy 0.28 vs 0.31 at Ra 1e8), patchy by step 12, worse than
  persistence at step 30 (`docs/report_notes.md` section 19).
* 2026-12-01: scaling-law reading (owner, after Lecture 18): is the error capped by data or by model size? No GPU
  time. `rbbench.scaling` (Muennighoff's effective data, the floor fit L = E_m + B/D'^β, contrasts, gaps; tested in
  `tests/test_scaling.py`), `scripts/scaling_findings.py` (called by `findings.py`; writes
  `outputs/findings/scaling/`) and `final_figures.scaling_law` (`fig_scaling`). Uses annealed endpoints only (4 h
  core, dedicated 1 h, 20-min search runs), with validation loss.
  * CNextU-Net is capped by training time: 3–4× training halves the loss, 10× data gives 2–8%, floor 33–41% of the
    loss.
  * TFNO is closest to a capacity limit: training ≈ validation loss, floor 50–68%, consistent with its Fourier
    truncation.
  * AViT as released memorises the 10% subset (validation 3.1× training). Corrected, it behaves like CNextU-Net.
  * The solver gives E ≈ 0 (< 0.1% of the loss), so E_m is the capacity term.
  * The floor depends on R* and on the 20-min points; the direct tests do not.
  * `reports/final_acl.tex`: new Section 9 and Section 12 "Future Work" (the model-size sweep, more TFNO modes, 30%
    data and a 16 h run; ~35–53 GPU-h, not run for lack of time). Abstract and Conclusion updated. 33 pages, clean
    build. 246 tests pass. `docs/report_notes.md` section 20.
* 2026-12-01: `reports/` reorganised (owner). The abstract, the mid-project report (`midproject.tex`, the submitted
  `project_check_in.pdf`) and the mid-project figures moved to `reports/earlier_submissions/` (`git mv`). The final
  report's three shared figures are now also drawn into `reports/figures/final/` by `final_figures.py`
  (pixel-identical), so `final_acl.tex` reads only `figures/final/`. `report_figures.py` writes to the new folder.
  `.gitignore` covers by-products in subfolders. All three documents build (final 33 pages, mid-project 20).
  `docs/report_notes.md` section 21.
* 2026-12-01: `reports/final_acl.tex` abstract, main findings regrouped (owner): (2) AViT most accurate and stable,
  CNextU-Net second and most robust to noise, TFNO fastest for single forecasts (133–135 ms per 30 steps); (3) a new
  point on the two upstream errors: 2-D AViT attends along one axis (reported on GitHub, corrected for our runs, AViT
  as released in an appendix) and the released TFNO was trained without its Fourier layers (fixed upstream; our TFNO
  uses the fixed code). Later findings renumbered (4)–(8). 33 pages, no overfull lines or undefined references.
* 2026-12-01: abstract findings (1) and (3) merged (owner): (1) the released checkpoints reproduce the paper's test
  VRMSE, which validates the pipeline, but The Well's code has two errors (released TFNO trained without its Fourier
  layers, fixed upstream, our TFNO uses the fixed code; 2-D AViT attends along one axis, reported and corrected).
  Findings now (1)–(7). 33 pages, no overfull lines or undefined references.
* 2026-12-01: `reports/final_acl.tex`, Future Work opens with a new item "Model size under a fixed budget" (owner): the
  families were compared at one matched size (~18.6M), but a smaller model takes more steps in the same GPU time, which
  the scaling-law reading suggests would help CNextU-Net and the corrected AViT (training-time capped) and maybe not
  TFNO (truncation). Test: equal-budget size sweep (half and quarter width, 1 h / 4 h, 10% / 100%, one seed), error
  against size per budget, families compared at their best size; data on node disk, learning rate searched per size;
  twelve 4 h runs, ~65 GPU-h held (~2,600 SU). Not run. Limitations gains (i). 33 pages, clean build.
* 2026-12-01: `reports/final_acl.tex`, model table (`tab:models`) now one column wide (`table`, `\columnwidth`) without
  the "Relation to Released Checkpoint" column (owner). The model citations moved to the caption (in the cells they
  made the table 74 pt too wide), and the caption keeps AViT's width change (384 -> 432, parameter matching), stated
  nowhere else. Page 2, right column; 33 pages, clean build.
* 2026-12-01: `reports/final_acl.tex`, `tab:models` caption now says how each model relates to The Well's code
  (owner): CNextU-Net is the published configuration, identical to the released checkpoint; TFNO is the published
  configuration with the corrected forward pass that uses its Fourier layers (Appendix B); AViT as before. The longer
  caption moves the table to the top of page 3 (a shorter wording did not keep it on page 2). 33 pages, clean build.
* 2026-12-01: `reports/final_acl.tex`, all figure and table captions at 9 pt instead of acl.sty's 10 pt (owner):
  `\DeclareCaptionFont{9pt}` and `\captionsetup{font=9pt}` in the preamble; acl.sty unchanged. 33 pages, clean build.
* 2026-12-01: `reports/final_acl.tex`, References and baselines (c) reworded to explain the solver baseline (owner):
  Dedalus, the code that generated the data, restarted from the models' last input frame on the full and coarser
  grids (Section 6), to show what a classical method achieves at each cost, against the weak-baseline concern.
* 2026-12-01: `reports/final_acl.tex`, Data and Methods: the solver is no longer item (c) of "References and baselines"
  (now "Two references are shown next to them in every result": released CNextU-Net, persistence). It has its own
  paragraph, "Numerical solver (separate study)": run after training, Dedalus restarted on the full and coarser grids,
  asks at what cost a classical method reaches the networks' accuracy (weak-baseline concern); three regimes and 30
  rollouts, so it does not enter the other results (owner). Also capitalised "It is hard to beat…".
* 2026-12-01: `reports/final_acl.tex`, `\raggedbottom` in the preamble (owner asked about a blank band before "Onset and
  developed convection" on page 3). acl.sty's `\flushbottom` stretched the space between paragraphs so every column
  ended at the same height; the log's "Underfull \vbox" warnings (about a dozen) were these. Now 0; 33 pages, clean.
* 2026-12-01: `reports/final_acl.tex`, one-step test table (`tab:test`) caption points to the solver table for the
  solver's comparison (owner, option 1). A solver row was not added: the solver ran only on 30 developed windows (three
  regimes, Pr = 1, starts 80 / 140), not on all 196 windows of the 175 test trajectories, so it cannot fill the
  table's columns comparably; running it on every window (~34,300 restarts on one coarse grid) needs owner approval.
* 2026-12-01: `reports/final_acl.tex`, Results: the detailed "Error around each trajectory's onset" paragraph moved
  unchanged to Appendix E (Additional Results, `app:onset`, next to `fig:onset`) (owner). The main-text "One-step
  test error" paragraph rewritten as five plain findings from Table 4: AViT most accurate in every column at 4 h;
  training time over data (developed error −3 to −5% for 10x data, −28 to −35% for 4 h vs 1 h, TFNO −8 to −15%); onset
  errors 4–7x developed, persistence wins onset (0.116) but is 2–5x worse in developed (0.229), models beat it from ~20
  frames before t_on; seeds agree; paper protocol same ranking. The owner's commented-out released-model line kept.
  33 pages, clean build.
* 2026-12-01: `reports/final_acl.tex` shortened (owner): main body plus references 22 → 16 pages, main-body prose 8,179
  → 5,399 words, nothing removed but repetitions. Section 3 folded into Section 1; new Appendices G (solver), H
  (uncertainty) and I (scaling law); `tab:headline`, `fig:curves`, `tab:compute`, `fig:time`, `tab:conformal`,
  `tab:uqcond` and `fig:uqrel` moved to appendices. 34 pages in all, clean build (`docs/report_notes.md` section 22).
* 2026-12-01: `reports/final_acl.tex`, uncertainty moved out of the main text (owner): abstract finding (6) on conformal
  intervals removed (findings now (1)–(6)), and the Uncertainty Quantification section merged with its details into
  Appendix H; main-text pointers in Section 1, the choice table, negative result (e) and the Conclusion. Main text ends
  on page 14; 34 pages, clean build (`docs/report_notes.md` section 22a).
* 2026-12-01: `reports/final_acl.tex` is edited in Overleaf (pdfLaTeX), so layout checks now use pdfLaTeX from TinyTeX
  (`~/Library/TinyTeX`), not tectonic (XeTeX breaks pages differently: 34 vs 33 pages). Build commands in
  `docs/report_notes.md` section 22a.
* 2026-12-01: `reports/final_acl.tex`: pattern correlation removed (Appendix E, its main-text mentions and the
  Appendix C table row; owner); Rollouts paragraph rewritten. Appendices A–K, 32 pages under pdfLaTeX.
* 2026-12-01: solver baseline extended to all three families with AViT as the main reference (owner); same matching
  rule (D29). `findings.py` no longer double-counts a job a run restarted in (TFNO 100% training cost 231 SU, not 349).
  Report Section 5, Table 6, Fig. 8 and Appendix F updated (`docs/report_notes.md` section 22a).
* 2026-12-01: uncertainty quantification removed from `reports/final_acl.tex` (owner): appendix and every mention;
  compute-table rows relabelled so the totals still add up. Code and outputs kept. Appendices A–J, 29 pages
  (`docs/report_notes.md` section 22a).
* 2026-12-01: `reports/final_acl.tex` gains a cover page and a table of contents (owner), both unnumbered; page 1 is
  still the paper's first page. 31 pages under pdfLaTeX (`docs/report_notes.md` section 22a).
* 2026-12-01: `reports/final_acl.tex` Appendix F is now "Additional Measures", one subsection per measure (failure
  horizon, field-wise, by Rayleigh number, onset-aligned, spectrum, heat transport, Ra 1e10 snapshots), each with
  definition, purpose and results; Section 1 lists them with links (owner). 30 pages under pdfLaTeX.
* 2026-12-02: `reports/final_acl.tex` appendices made concise (owner): prose 4,980 -> 2,844 words, every table and
  figure kept; 27 pages under pdfLaTeX (`docs/report_notes.md` section 22a).
* 2026-12-02: final presentation (5-minute talk + 2 minutes of questions; owner): `reports/presentation/final_presentation.tex`,
  16:9 beamer in UCI colours, built with TinyTeX pdfLaTeX (beamer and pgf installed there with `tlmgr`). There is a
  title slide, then six slides following the professor's outline: the question and system (`fig_system`); data and
  method (models, 12 runs, VRMSE, onset split, baselines); main result 1, AViT most accurate and stable (100% / 4 h
  table and `fig_snapshots_fractions…1e8`); main result 2, training time over data (`fig_data_scaling`, scaling-law
  reading); what did not work (the AViT and TFNO bugs, onset, storage, the solver at Ra 1e6; top row of
  `fig_avit_fix`); and takeaways. Three backup slides follow (pipeline check, solver, cost). Each slide has a timed
  speaker script in `\note{}` (655 words, ~4.7 min). Figures are read from `../figures/final/`; numbers are from
  `reports/final_acl.tex`. 10 pages, no overfull boxes.
* 2026-12-02: final presentation, backup slides extended (owner): after the talk come a linked index slide ("Backup
  slides") and one slide per measurement of the final report. Every backup slide's footer links back to the index.
  * Validation: pipeline check, released checkpoints rolled out, training curves, AViT as released vs corrected.
  * Cost: accuracy against cost, and cost to train and to use.
  * Accuracy: error along a trajectory, onset-aligned error, rollouts and failure horizon, error per field, error by
    Rayleigh number, Ra = 1e10 snapshots.
  * Physics: kinetic-energy spectrum, heat transport.
  * Separate studies: noise, solver, scaling law.
  Numbers are from `reports/final_acl.tex`. Uncertainty and pattern correlation are left out, as in the report.
  25 pages, no overfull boxes.
* 2026-12-02: final presentation, backup slide "AViT as released vs corrected" recomposed (owner: the images were too
  small). The three buoyancy panels of `fig_avit_fix` (truth, as released, corrected) are cropped one at a time with
  `trim` (`\avitpanel`), stacked at about half the slide width, and labelled on the image; the colourbar sits below
  them. The rollout plots were dropped, since their numbers are in the table. The table and two bullets are in the
  right column.
* 2026-12-02: final presentation, slide 6 "What did not work, and what we learned" recomposed (owner: the images were
  too small). The three AViT panels are stacked at about half the slide width on the left, using `\avitpanel`, now
  defined in the preamble. The four lessons are in one column on the right, with the same text. The speaker note now
  says "the middle image".
* 2026-12-02: final presentation, slide 6: the "Bugs in the benchmark code" item now also says that the released TFNO
  was trained without its Fourier layers (owner). To keep the slide clear of the footer, the storage item was
  shortened ("up to 2.8 h idle per run"; "Copy data to the node; budget GPU time.").
* 2026-12-02: final presentation, slide 6 (owner): the shared-storage item was removed, from the slide and from its
  speaker note. The onset item now explains onset in one line: runs start from a nearly still fluid, and convection
  takes 40–80 frames to develop (test t_on 41–78). Copying the last frame beats every model there (0.12 vs ≥ 0.22),
  and these windows dominate the means. The note says the same. Speaker script 669 words.
* 2026-12-02: final presentation, Takeaways slide, first point rewritten (owner): "Even with little data, the right
  architecture forecasts well: AViT trained on 10% of the data beats CNextU-Net and TFNO trained on all of it (0.045
  vs 0.049 and 0.107)". These are the one-step developed-flow VRMSEs at 4 h, from the report's Table 4. The speaker
  note was changed to match.
* 2026-12-03: `reports/final_acl.tex` main body shortened (owner; the professor found it long): the numerical-solver
  baseline moved to Appendix G (its own section, merged with the former solver details) and robustness to input noise
  to Appendix D.7 (Additional Measures); every main-body pointer updated. Main text ends on page 11 instead of 13; 27
  pages under pdfLaTeX, clean build (`docs/report_notes.md` section 22a).
* 2026-12-03: `reports/final_acl.tex`: Section 1 renamed "System and Methodology"; the pipeline-check section folded
  into it as a run-in paragraph (owner). Main sections 1-6; 27 pages, clean build.
* 2026-12-03: `reports/final_acl.tex` main body regrouped (owner): 1 Introduction, 2 Methodology, 3 Experiments and
  Results (3.1 accuracy, 3.2 cost, 3.3 scaling law), 4 Discussion and Conclusion, 5 Limitations and Future Work.
  27 pages, clean build.
* 2026-12-03: `reports/final_acl.tex` Fig. 3 (one-step test error by window) redrawn with the 100% models only
  (`scripts/final_figures.py` `test_by_window(fraction=1.0)`); caption and text updated (owner).
* 2026-12-03: `reports/final_acl.tex`: pipeline check moved to Experiments and Results as subsection 3.1 (owner).
* 2026-12-03: `reports/final_acl.tex`: Table 2 and Fig. 2 (pipeline check) moved to the bottom of page 3 as one float (owner).
* 2026-12-03: `reports/final_acl.tex`: scaling-law reading moved to Appendix H (its own section, merged with the
  former details); main-body pointers updated. Main text ends on page 9 (owner).
* 2026-12-03: `reports/final_acl.tex` appendix reordered (owner): B "Errors in The Well's Code" (B.1 TFNO, B.2 AViT),
  C recipe, D metrics, E "The Models Seen from Different Angles" (was Additional Measures), F solver, G scaling law,
  H resources, I issues.
* 2026-12-03: `reports/final_acl.tex`: Appendix E.8 (Ra = 1e10 snapshots) removed with its references (owner).
* 2026-12-03: `reports/final_acl.tex`: cost subsection moved to Appendix E.8 "Cost to Train and to Use"; main text
  ends on page 8 (owner).
* 2026-12-03: `reports/final_acl.tex`: new subsection 3.3 "Findings from the Additional Measures" summarising
  Appendix E's significant comparisons per model (owner).
* 2026-12-03: `reports/final_acl.tex`: "Results and Discussion" merged into Section 3 as the closing "Overall."
  paragraph of 3.3; Table 5 unchanged (owner).
* 2026-12-03: `reports/final_acl.tex`: Section 3.3 cut to one paragraph; Table 5 gains rows for field, Rayleigh-number
  and spectrum findings and the scaling-law reading, with appendix pointers (owner).
* 2026-12-03: final presentation, Takeaways and a new Limitations slide (owner). Takeaway 3 ("spend the budget on
  training time") and the "Next:" line removed; two takeaways added from the additional measures (final report,
  Table 5 and Appendix E): low error does not guarantee the right physics (Nusselt median error AViT 5–7%, TFNO
  20–21%, CNextU-Net 49% though second in VRMSE; released CNextU-Net twice the true heat), and turbulence is the hard
  part (error ×5–13 from Ra 1e6 to 1e10; AViT's lead over CNextU-Net 1.6× → 5–7%). New slide 8 "Limitations" before
  the backups (report Section 5 (a)–(g): seeds on one subset, one size, one-step training and learning rate, fp32,
  solver at Ra 1e10, dropped extensions), now carrying "Thank you. Questions?". Backup slides unchanged. Speaker
  script 720 words (~5.1 min). 26 pages.
* 2026-12-03: final presentation, Limitations slide trimmed (owner): the fp32 and solver-at-Ra-1e10 items removed, and
  so are "not re-searched for the corrected AViT" and "only input-noise robustness was run". Four items remain (seeds
  and subset, one size, one recipe, extensions dropped); speaker note updated (no longer mentions full precision).
* 2026-12-03: final presentation, Takeaway 1 now labels the data fractions of its numbers (owner asked whether they
  mixed 10% and 100%): "VRMSE 0.045 at 10% vs 0.049 and 0.107 at 100%". The comparison is deliberate: AViT at 10%
  (0.0447) against CNextU-Net and TFNO at 100% (0.0489, 0.1074), 4 h developed one-step, report Table 3.
* 2026-12-03: final presentation, Takeaway 3: "the released CNextU-Net carries twice the true heat" removed (owner).
* 2026-12-03: final presentation, Limitations: the "Seeds and subset" item removed, and from the speaker note (owner).
  Three items remain: one size, one recipe, extensions dropped.
* 2026-12-03: final presentation, Limitations: "Seeds and subset" back as the last item, now saying what a seed sets
  (initial weights and data order; report Appendix C, `train.py`) (owner). Speaker note updated to match.
* 2026-12-06: `reports/final_acl.tex`, Table 5 (`tab:choice`): row "Shortest GPU time per training run" removed (owner: every run trained four hours of GPU time; waits do not matter for the choice). The held-time numbers stay in Appendix E.8. 27 pages, clean build.
* 2026-12-06: `reports/final_acl.tex`, Appendix G (scaling law) keeps only the three direct tests (owner): 10x data at the same training, more training on the same data, and validation/training loss. The effective-data formula (Muennighoff D', R*), the fitted floor E_m (table column, figure curves), the solver E ~ 0 paragraph, beta, the predicted 16-hour gain and the related caveats were removed; the law is kept as framing, not fitted. `fig_scaling` redrawn without fits (runs of one model and fraction joined; `final_figures.scaling_law`). Future work reworded to match. 26 pages, clean build; 246 tests pass. `rbbench.scaling` and its outputs are unchanged.
* 2026-12-06: `reports/final_acl.tex`, Appendix G: the 20-minute learning-rate-search endpoints removed (owner: not reliable; scored on another validation sample). The training effect is now 1 h -> 4 h only (CNextU-Net -50% / -53%, TFNO -27%, AViT -33% / -45%); points: 4 CNextU-Net, 3 TFNO, 2 AViT; caveat on the 20-minute sample removed. `fig_scaling` redrawn without them (`final_figures.scaling_law` filters `budget == "20m"`; x-axis in millions). 26 pages, clean build.
* 2026-12-06: `fig_scaling` (Appendix G) gains the corrected AViT's one-hour points (owner): the one-hour checkpoints of its four-hour runs, since it has no dedicated one-hour run (`scaling_findings.checkpoint_points` -> `outputs/findings/scaling/checkpoint_points.csv`; val loss 0.0052 / 0.0055, training loss 0.0044 / 0.0052 at 10% / 100%). Caption and Points paragraph say so. 26 pages, clean build; 246 tests pass.
* 2026-12-06: `fig_scaling` also gets TFNO 100% at 1 h from its four-hour runs' one-hour checkpoint (owner), so every model has 1 h and 4 h points at both fractions (`checkpoint_points` now takes (model, fraction) pairs). Table 17: TFNO more-training column -27% (10%) / -23% (100%, checkpoint). Caption and Points updated. 26 pages, clean build.
* 2026-12-06: `reports/final_acl.tex`, Appendix G: the scaling-law equation (eq:hoffmann) removed (owner): with the fit gone it was framing only, and its data term (samples processed) cannot express the 10% vs 100% test at equal samples. Retitled "What Limits Each Model: Data, Training Time or Capacity"; one sentence cites the scaling laws as motivation. Main-text "scaling-law reading" -> "test of what limits each model"; Future work refers to a scaling law of the form of Hoffmann et al. instead of Eq. (2); compute-table row relabelled. 26 pages, clean build.
* 2026-12-06: `reports/final_acl.tex` abstract (owner): "Each model is also measured against a numerical solver and noisy inputs" replaced by a sentence listing every angle of comparison (rollout stability, error per field and per Ra, spectrum, heat transport, noise, cost to train and use, cost against a solver); finding (4) shortened so it does not repeat the list. 26 pages, clean build.
* 2026-12-06: `docs/measurements_and_findings.md` (owner): every measurement in the final report, its noteworthy finding and where it appears (abstract finding, Table 5 row, text only), the measurements without a significant finding, and the analyses run but removed from the report.
* 2026-12-06: `reports/final_acl.tex`, abstract and Table 5 aligned (owner). Abstract (2) now also names every field, the spectrum, heat transport, training memory, the narrowing lead in turbulent flow, CNextU-Net second, TFNO least accurate; (3) adds that AViT on 10% beats the others on 100%. Table 5 gains a row "Little training data or training time" (AViT; finding 3) and is compacted (numbers moved from the "Best" column to the evidence column). Section 3.3 Main findings updated; Further findings drop "Training time matters more than data" and "One hour of training" (now in Table 5) and keep "What limits each model". Table 5 is defined before Fig. 6, so it sits on page 8 with the summary and the snapshots figure moves to page 9. 26 pages, clean build.
* 2026-12-06: `reports/final_acl.tex`, float placement (owner): Table 2 / Fig. 2 (pipeline check, one float) moved from the bottom of page 3 to the bottom of page 4 (defined at the start of Section 3.1, `[b]`), and Table 3 (one-step test error) from page 4 to the top of page 5 (defined after the one-step paragraph, before the rollout table, `[t]`). Fig. 3 now sits on page 4 below Fig. 2; page 3 is text only. Numbering unchanged; 26 pages, clean build.
* 2026-12-06: `reports/final_acl.tex`, tense pass over the whole report (owner): what we did in the past tense (were evaluated, kept, were trained, ran, consisted, took / kept the rate, used fp32, evaluated, was timed, averaged, differed, restarted / ran the solver, tested, changed one factor, was not re-tuned, were retried), results, definitions and the report's own narration in the present. No content changed; also fixed "to complete" -> "complete" (sentence had no verb), "change to method" -> "changed the method" and the typo "sharw  ed". 26 pages, clean build, float pages unchanged.
* 2026-12-06: `reports/final_acl.tex`, Fig. 6 (snapshots) and Table 5 (`tab:choice`) swapped (owner): Fig. 6 is defined first again, so it sits at the top of page 7 with Section 3.3, and Table 5 at the top of page 8 with Section 4. Numbering unchanged; 26 pages, clean build.
* 2026-12-06: `reports/final_acl.tex`, failure horizon made a main measure (owner): it was listed under "Additional measures" (Appendix E.1) although Table 4, Fig. 5 and the Rollouts paragraph already report it. Now defined at the end of Methodology's "Evaluation and VRMSE" paragraph (thresholds 1 / 2 / 5 and why); removed from the Additional-measures list (now (a)-(g)); Appendix E.1 deleted (its only unique fact, a tenth of the released CNextU-Net's rollouts exceeding 5, moved to the Rollouts paragraph); Table 5 and the Rollouts paragraph now point to Table 4 instead of E.1; Appendix E intro updated, subsections renumber E.1-E.7. 26 pages, clean build, float pages unchanged.
* 2026-12-06: `reports/final_acl.tex`, Appendix I (Encountered Issues): the issues table (`tab:issues`, Table 20) replaced by one brief paragraph (owner). Issues described elsewhere become pointers (shared file system -> Appendix H, $y$ placeholder -> A, The Well's code errors -> B, bf16 -> C, solver CFL -> F); only the I/O crashes and restarts, the nine launch failures and the queue waits (median 1-8 h, up to 12-15 h) are stated. 25 pages under pdfLaTeX, clean build.
* 2026-12-06: `reports/final_acl.tex`, Appendix I paragraph expanded (owner: too brief): one labelled sentence per issue (storage, queue, data, precision, The Well's code, solver) with its effect and handling, and a pointer to the appendix that covers it. Still 25 pages, clean build.
* 2026-12-06: `reports/final_acl.tex`, Appendix I: the issues table (`tab:issues`) restored in a shorter form with numbered rows (1)-(8) (owner), each row the issue and its effect / handling with an appendix pointer. The paragraph above it no longer repeats the table: it groups the rows by number (infrastructure (1)-(3), setup (4)-(5), The Well's code (6)-(7), solver (8)) and says why each group does or does not affect the results. 25 pages, clean build.
* 2026-12-06: `reports/final_acl.tex`, Section 3.2 one-step paragraph: one sentence on why TFNO trails (Fourier layers keep only |k_x| <= 12.6 while most of the one-step change is finer; it underfits and is too smooth), pointing to Appendices E.4 (spectrum) and G (what limits each model) (owner). The owner deleted the unfinished sentence on TFNO's one-hour 100% instability. Clean build.
* 2026-12-06: `reports/final_acl.tex`, Section 3.3 (Findings and Discussion) de-duplicated (owner): "Significant Results" cut to the pointer to Table 5 plus the verdict (AViT strongest at both budgets and fractions; CNextU-Net for noisy inputs, TFNO for the fastest single forecast), since the paragraph restated the table row by row. "Further Interpretations" keeps only what the main text does not say elsewhere: training time caps AViT and CNextU-Net, TFNO limited by truncation; onset deficit is velocity (models beat persistence on buoyancy); all three cheap to run; the solver item unchanged. Dropped as repeats of Section 3.2: the 30-step data gain, persistence's onset mean, the 20-frames-before-onset point. Clean build.
* 2026-12-06: `reports/final_acl.tex`, Section 3.3: "Further Interpretations" renamed "Beyond Model Choice" and rewritten as a four-item list (what limits each model, convection onset, cost of use, numerical solver), one or two plain sentences each (owner: hard to read). The solver item keeps only AViT's break-even numbers; CNextU-Net's and TFNO's stay in Appendix F. 25 pages, clean build.
* 2026-12-06: `reports/final_acl.tex`, Section 3.3 "Beyond Model Choice": the four-item list turned back into one paragraph of full, connected sentences (owner: no itemize). Same content. Clean build.
* 2026-12-06: `reports/final_acl.tex`, Section 3.3 retitled "Findings: Choosing a Model" (was "Findings and Discussion") and its first run-in heading "Model Choice by Use Case" (was "Significant Results"), to pair with "Beyond Model Choice" (owner). Clean build.
* 2026-12-06: `reports/final_acl.tex`, Limitations (d): "Training was one-step only" spelled out (owner): trained only one step ahead from true frames, never on their own predictions; rollout training such as the pushforward trick (Brandstetter et al. 2022) could make rollouts more stable. Clean build.
* 2026-12-06: `reports/final_acl.tex`, Section 5: Limitations rewritten from a lettered list into a paragraph (owner); same items in the owner's order (seeds/subset; recipe: learning rate, one size, one-step training with the pushforward note; fp32; solver time step; dropped extensions). Future Work's pointer "limitations (f) and (g)" (stale after the owner's reordering) now names them: the single model size and the missing 30% data fraction; "about 40 SU each" clarified as "about 40 SU per GPU-hour". Clean build.
* 2026-12-06: `reports/final_acl.tex`, Future Work aligned with the owner's shortened Limitations (seeds on one subset, learning rate, one size, fp32; the solver time step, one-step training and dropped extensions commented out): the intro now says the first item (model-size sweep) addresses the single size and the shared learning rate, re-searched per size, and with the next two would give a fitted scaling law; the "missing 30% fraction" pointer is gone (no longer a stated limitation). "Other directions" gains (iv) a second 10% subset draw, for the seeds-on-one-subset limitation. Clean build.
* 2026-12-06: `reports/final_acl.tex`, Future Work shortened by about 40% (owner): intro one sentence; model-size sweep kept with its cost and citations; TFNO modes merged with the 30% subset and 16-hour run ("More modes, data and training"); "Other directions" as four plain sentences (cheaper solver data, pattern correlation, uncertainty, second subset draw), all citations kept. Clean build.
* 2026-12-06: `reports/final_acl.tex`, References start on a new page (owner): `\newpage` before the bibliography replaced by `\clearpage` (in two-column mode `\newpage` only ends the column). Main text ends on page 8 (Future Work, left column), References from page 9.
* 2026-12-06: `reports/final_acl.tex`, Future Work "Other directions": pattern correlation and uncertainty restored (owner had commented them out), now saying what each aims at: correlation asks whether the flow's pattern is right, so a realistic but slightly displaced forecast is not penalised twice as under VRMSE; ensemble or conformal error bars show how far a forecast can be trusted, e.g. from which rollout step. Citations kept. Clean build.
* 2026-12-06: `reports/final_acl.tex`, Appendix I: the issues table (`tab:issues`) replaced by three paragraphs with inline (1)-(8) (owner): infrastructure (1) storage rate and stalls, (2) I/O crashes and launch failures, (3) queue waits; setup (4) y placeholder, (5) bf16/fp32; The Well's code (6) released TFNO, (7) AViT attention; and (8) the solver's CFL factor. Each explained with its effect and handling. Clean build.
* 2026-12-06: `reports/final_acl.tex`: unnumbered "Appendices" heading (`\section*`, same style as References) added before Appendix A (owner). It starts the right column of the last references page, as Appendix A did. Clean build.
* 2026-12-06: final presentation synced with the final report (owner). Takeaways rewritten to follow the abstract's findings and Section 3.3: (1) check the benchmark code (AViT axis error; released TFNO without Fourier layers still reproduces the published score), (2) corrected AViT strongest at both data sizes and budgets (every field, spectrum, heat transport 5-7%, least memory; lead narrows 1.6x -> 5-7% in turbulent flow), (3) training time over data (3-5% vs up to 35%), (4) each family has its use (CNextU-Net noisy inputs, TFNO fastest single forecast); "Thank you. Questions?" moved onto it. Limitations slide removed. Slide 4 "Scaling law" -> "Direct tests" (no law fitted in the report), note to match. Backup slides kept with their links, index regrouped by the report (Validation: Sec. 3.1/App. B; Training: App. C; Accuracy in detail: Sec. 3.2; Separate studies: App. F, G; Additional measures: App. E) and frames reordered to match; the scaling backup is now "What limits each model" with the report's table (validation/training ratio instead of the removed fitted floor and Muennighoff formula). 25 pages; the only warning is the existing 2.3 pt overflow on the AViT backup slide.
* 2026-12-06: `reports/final_acl.tex`, capitalisation made consistent (owner): every section/subsection title and run-in heading in title case (words of four or more letters capitalised; e.g. "in Terms of", "Error Around Each Trajectory's Onset", "Kinetic-Energy Spectrum", "Error per Field", "One-Step Test Error", "Learning-Rate Search", "CNextU-Net Is Capped by Training Time"). The Rollouts labels "Four-hours" / "One-hour" became "Four Hours." / "One Hour.". Body sentences and captions already started with capitals. Clean build.
* 2026-12-06: final presentation, system slide: bullet "Classic model of convection in the atmosphere, oceans and stars" added (owner); left column widened 0.38 -> 0.41 and the gap above the question box reduced so the box stays clear of the footer. Speaker note gains the same point.
* 2026-12-06: final presentation, data-and-method slide: the data bullet now names the four fields (buoyancy (temperature) b, pressure p, velocity (u, w)); speaker note matches (owner).
* 2026-12-06: final presentation: new slide 5 "Where CNextU-Net and TFNO Are Useful" after the AViT result (owner), from the report's Table 5 and Appendices E.5-E.7. CNextU-Net, the robust choice: second in accuracy (0.049; 88-89% of rollouts below VRMSE 1), most robust to noise (x1.47 at sigma 0.2 vs AViT x1.74, so level in absolute error), slowest inference and 61 GB. TFNO, the fast choice: 133-135 ms per 30 steps, heat transport second (20-21% vs CNextU-Net 49%), least accurate and too smooth. Comparison table of the three (noise, forecast time, Nusselt error, one-step VRMSE, 100% / 4 h). Speaker note ~35 s; the talk is now about 5.5 min. 26 pages.
* 2026-12-06: final presentation, backup index slide redesigned (owner: looked messy): four boxes with a blue title bar and a light body, each naming the report section it backs ("Report: Sec. 3.1, App. B"). Top row, three equal-height boxes: Validation, Accuracy in Detail, Training and Studies; bottom, one full-width box: Additional Measures (App. E) in two columns of four. Labels shortened so none wraps; every entry still links to its slide, and every backup slide links back.
* 2026-12-06: final presentation, slide 5 (CNextU-Net and TFNO uses) decluttered (owner): each model now has a shaded box with three short bullets (CNextU-Net: second most accurate, least affected by noisy inputs, slowest and most memory; TFNO: fastest single forecast, better heat transport than CNextU-Net, least accurate and too smooth); the numbers live only in the comparison table, now in a larger font. Speaker note unchanged.
* 2026-12-06: final presentation, backup index: blue box backgrounds removed (owner). Each group is now a blue bold title over a thin gold rule, a grey "Report: ..." line and its linked entries, on the plain slide background; same layout and links.
* 2026-12-06: final presentation, slide "Training Time Matters More than Data" (owner): new figure `fig_pres_time_vs_data` (`scripts/final_figures.py` `presentation_time_vs_data`): (a) one-step VRMSE over all windows and (b) VRMSE after 30 steps over all 525 rollouts (starts 20, 80, 140) against the data fraction at 1 h / 4 h, (c) validation against training loss as in the report's Fig. 13b, re-encoded to the slide's legend (filled 4 h, open 1 h; marker size = data fraction). Bullets now use these measures: 10x data one step -4 to -7%, 30 steps +3 to -11%; 4 h vs 1 h one step -56 to -81%, 30 steps -21 to -53% (seed means, fraction_comparison.csv). The data-scaling and val/train panels became shared helpers (`_scaling_panel`, `scaling_points`, `_val_train_*`); the report's figures regenerate pixel-identical (fig_loader, which re-rendered 2 px wider, restored from git).
* 2026-12-06: final presentation, "Training Time Matters More than Data" redone (owner: wanted the appendix figure itself, and no 30-step panel): the report's `fig_scaling.pdf` (Fig. 13: loss against training samples processed; validation against training loss) is shown unchanged on the right, beside `fig_pres_time_vs_data` (now a single panel: one-step VRMSE over all windows vs data fraction, 1 h / 4 h, own legend, same height). Bullets: 10x data one step -4 to -7%; 4 h vs 1 h -56 to -81%; AViT/CNextU-Net limited by training time; TFNO high loss even on training data. Speaker note updated.
* 2026-12-06: final presentation, "Training Time Matters More than Data": one combined figure with a single legend (owner: two legend sets). `fig_pres_time_vs_data` now has three panels: (a) one-step VRMSE over all windows vs data fraction, redrawn in fig_scaling's encoding (filled 100% / open 10%, small marker 1 h / large 4 h, "1 h" and "4 h" labels), and (b, c) the report's Fig. 13 panels drawn by the same code (`_scaling_law_panels`, split out of `scaling_law`; fig_scaling.png regenerates pixel-identical). Legend: models, 100% / 10% data, 1 h / 4 h marker size, released CNextU-Net, persistence.
* 2026-12-06: final presentation, "Training Time Matters More than Data": merged-legend figure reverted (owner: it broke the reading). Back to the one-step panel (`fig_pres_time_vs_data`, own legend: solid/filled 4 h, dashed/open 1 h) beside the report's `fig_scaling.pdf` unchanged; speaker note as before. `_scaling_law_panels` stays as a helper of `scaling_law` (fig_scaling unchanged).
* 2026-12-06: final presentation, "Training Time Matters More than Data": the loss-against-samples panel removed (owner). The slide now shows the one-step panel beside `fig_pres_val_train` (`scripts/final_figures.py` `presentation_val_train`): the report's Fig. 13b alone (validation against training loss), drawn by the same helpers, with its own legend (models; 100% / 10% data). Speaker note updated.
* 2026-12-07: final presentation, new slide 4 "Evaluated from Many Angles" after "Data and Method" (owner): a 4 x 2 grid of the report's figures, one per analysis, to show the range of evaluation. Accuracy: along a trajectory (onset vs developed), 30-step rollouts and failure horizon, by Rayleigh number, around onset. Physics, robustness and cost: energy spectrum, heat transport (Nusselt), noisy inputs, numerical solver. Every thumbnail and name links to its backup slide, and a last line links the rest (error per field, accuracy against cost, cost to train and use, what limits each model, pipeline check). Speaker note ~20 s, so the talk is about 5.8 min. 27 pages; the only warning is the existing 2.3 pt overflow on the AViT backup slide.
* 2026-12-07: final presentation, "Evaluated from Many Angles": row titles ("Accuracy", "Physics, robustness and cost") removed (owner). Also fixed: the sentence above the grid never showed, because beamer read the brace group after the frame title as a subtitle, which this theme does not print; `\noindent` before it makes it body text.
* 2026-12-07: final presentation, "Evaluated from Many Angles": the sentence above the grid removed (owner); the slide is the eight linked figures and the "Also" line.
* 2026-12-07: final presentation, three changes (owner):
  * "Training Time Matters More than Data" moved to the backups as `bk-time` ("Backup: training time matters more than data"), before "What limits each model", and listed in the index under Training and Studies (top-row boxes now 1.85 cm). Takeaway 3 still states the result. Talk now ~5.0 min (seven content slides).
  * "CNextU-Net and TFNO Usecases": the comparison table now comes first, the two model boxes below it.
  * "Evaluated from Many Angles": a 3 x 2 grid (rollouts, Rayleigh number, spectrum; heat transport, noise, solver). "Along a trajectory" and "around onset" moved to the linked "Also" line with per field, accuracy vs cost, cost to train and use, time vs data, what limits each model and pipeline check. Note updated.
* 2026-12-07: final presentation, Takeaway 3 "Training time matters more than data" (now backup only) replaced by "Look beyond a single score", from the "Unexpected Findings and Practical Lessons" slide (owner): a matching score hid two errors in The Well's code, and onset windows (where copying the last frame wins) dominate the all-window mean; inspect the predictions and report onset and developed flow apart. Speaker note rewritten for the three items (the owner had commented out the "check the benchmark code" item).
* 2026-12-07: final presentation, Takeaway 3 generalised (owner: no one-by-one specifics): "Look beyond a single score: an average can hide errors in the code and is skewed by the hardest phase of the flow; inspect the predictions and break the error down before ranking models." Speaker note to match.
* 2026-12-07: question preparation for the final presentation (owner): `reports/presentation/qa_prep.md` and `qa_prep.pdf` (3 pages; printed from the Markdown with headless Chrome, no pandoc on the Mac). Physics and metrics (Nusselt, Prandtl, VRMSE thresholds, persistence at onset), the models (why TFNO is weak, the released TFNO and AViT code errors, the released CNextU-Net over rollouts, AViT memory, the upstream PR), experimental design (seeds, significance, fairness, generalisation, pipeline check, rollout training, fp32, cost) and the solver (limits, matching rule, break-even = 206 SU / (solver - AViT SU per forecast)).
* 2026-12-07: final presentation, Takeaway 3 reworded for clarity (owner: vague): "A good score is not enough: a correct-looking score can hide code errors, and an average can be dominated by one phase of the flow. Look at the predictions, and report the error for each phase." Speaker note to match.
* 2026-12-07: final presentation, footer title in title case (owner): "Data–Compute Trade-Offs in Neural Forecasting of Rayleigh–Bénard Convection". Backup slides keep their own footer.
* 2026-12-07: `reports/presentation/qa_prep.{md,pdf}` cut to the owner's nine questions, numbered in their order (Nusselt, TFNO weak, released TFNO error, AViT error, solver limits and break-even, released CNextU-Net over rollouts, seeds, VRMSE thresholds, Prandtl); Q1 rewritten as a plain explanation with a short spoken answer. The questions Claude had added are dropped. 3 pages.
* 2026-12-08: final presentation, "CNextU-Net and TFNO Usecases": the comparison table replaced by two bar charts (owner), `fig_pres_noise_time` (`scripts/final_figures.py` `presentation_noise_time`, 100% data, 4 h): error increase with noisy inputs (one-step developed VRMSE at sigma 0.2 over clean, noise_robustness.csv: +47 / +62 / +74%) and time for a 30-step forecast (batch 1, one A100, mean over each model's runs, resource_use.csv: 248 / 134 / 169 ms). Heat transport and one-step VRMSE dropped from the slide. The corrected AViT is drawn in the deck's AViT green. Speaker note no longer mentions TFNO's heat transport (the owner had removed that bullet).
* 2026-12-08: final presentation, "Main Result: AViT is the Most Accurate and Most Stable": the results table replaced by a bar chart (owner), `fig_pres_accuracy` (`scripts/final_figures.py` `presentation_accuracy`): test VRMSE in developed flow at 100% data, 4 h (seed mean, fraction_comparison.csv), 1 step ahead and 30 steps ahead (rollouts from frame 80), horizontal bars for AViT 0.043 / 0.34, CNextU-Net 0.049 / 0.52, TFNO 0.107 / 0.57, released CNextU-Net 0.038 / 0.63 and persistence 0.229 / 0.86 (references in greys, below a thin rule). The three bullets are kept under it.
* 2026-12-08: final presentation, both new bar charts redrawn at their printed size (owner: looked compressed and hard to read): `fig_pres_accuracy` at 2.42 x 1.5 in (0.44 of the 5.51 in slide text width; reference labels shortened to "Released" and "Persistence", panel titles "1 step" / "30 steps") and `fig_pres_noise_time` at 3.97 x 1.5 in (0.72), fonts 7-8.5 pt as seen, "lower is better" moved to the slide captions. Both slides fit; only the existing AViT backup overflow remains.
* 2026-12-08: final presentation, Main Result chart changed from bars to a slope chart (owner): `fig_pres_accuracy` draws one line per model from "1 step" to "30 steps" (log scale, 2.42 x 1.6 in at printed size), values on the left, values and names on the right, labels spread apart where lines end close together (`_spread`); released CNextU-Net dashed dark grey, persistence dotted grey. Caption: "Test VRMSE in developed flow (log scale); lower is better".
* 2026-12-08: final presentation, Main Result slide: columns swapped (owner): the slope chart, its caption and the bullets on the left (0.44), the 10% / 100% snapshots on the right (0.54). Speaker note now says "the chart on the left" and "the pictures on the right".
* 2026-12-08: final presentation, Usecases slide: the noise and time charts are now two separate figures (`fig_pres_noise`, `fig_pres_time`, each 2.25 x 1.5 in at printed size; `presentation_noise_time` writes both, `fig_pres_noise_time` removed) placed 1.4 cm apart, so each sits above its model box (owner: too close together).
* 2026-12-08: final presentation, Main Result slide redesigned (owner: composition not polished). Two equal columns with blue headings. Left, "Error over a 30-step forecast": the slope chart (2.6 x 1.45 in), a one-line caption and a light box with three one-line takeaways (AViT best at both data sizes and budgets; TFNO blurs the plumes; Released best at 1 step, drifts more). Right, "Buoyancy after 30 steps" (Ra = 1e8, 100% data): new `fig_pres_snapshots` (`presentation_snapshots`): true flow, AViT, CNextU-Net and TFNO stacked, names on the left in model colours, one colour bar; it replaces the 7-panel 10%/100% figure on this slide (that figure stays in the report and backups). All figures drawn at printed size; the slide fits.
* 2026-12-08: final presentation, Main Result slide headings (owner): "Ra = 10^8, 100% data" removed from the right heading; "Buoyancy after 30 steps" centred over the image panels (0.31-0.94 of the snapshot figure, past the name column) and "Error over a 30-step forecast" centred over the chart.
* 2026-12-08: final presentation, Main Result snapshots enlarged (owner: white space on the left): `fig_pres_snapshots` name column 0.8 -> 0.68 in, panels 1.64 -> 1.86 in wide (same 2.6 in figure); the heading is re-centred over the panels (0.26-0.98 of the figure). Slide still fits.
* 2026-12-08: final presentation, Main Result snapshots enlarged again (owner): colour bar removed from `fig_pres_snapshots` (a small "brighter = warmer" note under the names instead), panels 2.17 in wide in a 2.865 in figure; columns now 0.46 (chart) / 0.52 (images); chart redrawn at 2.53 in; heading re-centred (0.23-0.99). First bullet shortened to fit one line: "AViT: best at every data size and budget". Slide fits.
* 2026-12-08: `reports/final_acl.tex`, main-body figures (owner):
  1. Fig. 2 (released checkpoints' error by window) removed; Table 2 is now its own `table*`. Section 3.1 says the released TFNO's error "tracks persistence" without the figure and keeps the 96% onset share (Appendix D); Appendix B.1's pointer to the figure is dropped (its 0.193 vs 0.229 numbers stay).
  2. One-step error by window (now Fig. 2) is one column wide: `test_by_window` draws it at 3.03 in (`COL`), legend in 3 columns, onset labels shortened to "onset" / "developed" (`onset_zone(compact=True)`).
  3. Rollouts figure keeps only the four-hour row, (a) error and (b) survival; caption says the one-hour models are in Table 4.
  4. Snapshot figure shows only the 100% models, one column wide: new `report_snapshots` (`fig_snapshots_f100_buoyancy_step30_*`; true flow, AViT, CNextU-Net, TFNO stacked, colour bar), sharing `_stacked_snapshots` with the slide's `fig_pres_snapshots`. Defined before the rollouts figure so it lands on page 6 next to its text; it is now Fig. 4 and the rollouts figure Fig. 5.
  * `AVIT_GREEN` keeps the slide and report figures' corrected AViT green when `use_main_style()` is active (it greys out "avit").
  * 25 pages, no undefined references (the existing 0.77 pt float overrun remains).
  * Presentation: the error-by-window and rollouts backup slides were re-laid out for the new figures (rollouts figure on top, table and notes below); the Ra = 1e10 backup no longer says "same layout as the main result slide".
* 2026-12-08: `reports/final_acl.tex`, four analyses brought into the main text (owner), each with a compact figure drawn by `scripts/final_figures.py`; the appendix sections keep their detail:
  1. Sec. 3.1 (renamed "Checks of The Well's Checkpoints and Code"): paragraph "The Well's AViT as Released" and Fig. `fig_avit_main` (`avit_main`: true flow, AViT as released, AViT corrected after 30 steps, one column). 100% / 4 h: developed 0.064 -> 0.043, 30 steps from frame 80 0.83 -> 0.34, rollouts below VRMSE 1 61% -> 96%.
  2. Sec. 3.2: "Error Around Onset" replaces the old onset paragraph, with `fig_onset_main` (`onset_main`: one-step error against window start minus t_on, 100% models, released, persistence, one column). States onset 27% of windows / 87% of the released model's all-window mean (96% paper protocol) and the reversals (our CNextU-Net 1.7x better over all windows, released 1.3x better developed; TFNO level with persistence over all windows, 2.1x better developed); ranking by developed convection.
  3. New Sec. 3.3 "A Numerical Solver and Noisy Inputs" (Findings is now 3.4): `fig_solver_main` (`solver(regimes=(1e6, 1e8), fig_name=...)`, full width, Ra = 1e6 and 1e8 only; Ra = 1e10 left to Appendix F) and `fig_noise_main` (`noise_main`: one-step developed VRMSE against sigma, 100% models and persistence, one column). Solver text first so its full-width figure lands with it.
  * Section 2's Additional Measures, Sec. 3.4 and Table 5 point to the new sections. 26 pages, no undefined references. The `\clearpage` before the References is no longer in the file (not removed here), so the References follow the main text on page 9.
* 2026-12-08: `reports/final_acl.tex`, Section 2 "Additional Measures" restructured (owner): "Measures with significant results" — (a) onset (Sec. 3.2), (b) solver and (c) noise (Sec. 3.3) in the main text; (d) per field, (e) by Ra, (f) spectrum, (g) heat transport, (h) cost, (i) what limits each model summarised in Table 5 / Sec. 3.4 with appendix details — and "Supporting analyses" with no separate finding (training curves and learning-rate search, VRMSE variants and onset definition, released checkpoints rollouts, resource accounting, issues). Flow snapshots no longer listed. 26 pages, clean build.
* 2026-12-08: `reports/final_acl.tex`, Figs. 5 (onset) and 6 (snapshots) captions shortened (owner): the averaging details, legend contents, AViT-correction note and colour-range explanation were dropped.
* 2026-12-08: `reports/final_acl.tex`, Sec. 3.2: the onset figure (`fig_onset_main`) replaced by Table 4 `tab:onsetsplit` (owner): one-step VRMSE at 100% / 4 h with ranks over all windows, onset and developed; onset share of each all-window mean (AViT 66%, CNextU-Net 72%, TFNO 61%, released 87%, persistence 16%); developed error with other onset cuts (25% / 50% of developed kinetic energy, frame 50), which moves developed errors by at most 5% and changes no ranking. Computed from the per-window evaluation outputs and tasks/onset_test.json. Paragraph renamed "Onset and Developed Convection": the split reverses the ranking at both ends (released last over all windows, first developed; persistence first in onset, last developed); the cut position matters much less than making it. Table defined after the one-step table so numbering follows the text.
* 2026-12-08: `reports/final_acl.tex`, Table 4 (`tab:onsetsplit`) cut to a one-column table (owner: too much): one-step VRMSE over all windows / onset / developed for AViT, CNextU-Net, TFNO, released CNextU-Net, persistence (100% data, 4 h), best per column in bold. Ranks, onset shares and the other onset cuts removed from the table; the paragraph text unchanged.
* 2026-12-08: `reports/final_acl.tex`, float layout reworked so floats sit by their text (owner: hard to follow). Full-width floats go to the top of the page after their definition, so each is now defined about a page before its discussion:
  * Table 2 before "Evaluation and VRMSE" (p3); Table 3 before Section 3.2 (p4); Tables 4, 5 and the rollouts figure before "Onset and Developed Convection" (p5-6); snapshots figure (now Fig. 6, `[!b]`) before "Rollouts" (p6); solver figure (now Fig. 7) before "What the Predictions Look Like" (p7); Table 6 inside Section 3.3, so it lands at the top of p8.
  * `\newpage` before Section 4, so Limitations and Future Work sit under Table 6 on the last main page (p8); this relies on Section 3.4 ending in the right column of p7.
  * Main text: every float on the page of its discussion or the next, where that paragraph continues. Fig. 1 stays on p2 (p1 has the abstract).
  * Appendix sections C-I each start with `\clearpage`, so a section's floats are output before the next section (all within about a page of their text). Report 26 -> 31 pages, with some half-filled float pages; reverting those seven `\clearpage` lines restores 26 pages.
  * Backup before the change: scratchpad `final_acl_before_float_layout.tex`. Helper scripts: scratchpad `movefloat.py`, `floatpos.py`.
* 2026-12-08: `reports/final_acl.tex`, Fig. 6 (snapshots) moved to the top of the right column on p6 (`[!t]`, defined with the solver figure just before Section 3.3), with the text in the left column (owner). Numbering unchanged; Table 6 and Section 4 still on p8.
* 2026-12-08: `reports/final_acl.tex` (the owner had removed the `
ewpage` before Section 4): Table 6 now defined just before Section 3.4, so it lands at the top of p8; Fig. 8 (noise) moves up to p7 with the solver figure. p7: Figs. 7-8, Sections 3.3-3.4 and the start of Section 4; p8: Table 6, the rest of Section 4 and the References.
* 2026-12-08: `reports/final_acl.tex`, Future Work shortened and refocused on the comparison (owner): (1) a scaling-law analysis (sizes, 10/30/100% data, 1-16 h; Hoffmann-form law per family to show whether data, training time or size limits each model and to compare families at their best size; doubling TFNO modes); (2) a fairer recipe (learning rate per family and size, more seeds and a second 10% draw for error bars); (3) measures beyond pointwise error (spatial correlation, ensemble / conformal error bars). Coarse-grid solver training and the GPU-hour cost note dropped. Table 6 and Fig. 8 positions unchanged; 30 pages.
* 2026-12-08: `reports/final_acl.tex`, "What limits each model" brought into the main text (owner): a short paragraph at the end of Section 3.2 (10x data -5 to -12% validation loss vs 4 h instead of 1 h -23 to -53%; CNextU-Net and AViT validation 1.16-1.47x training loss, limited by training time; TFNO 1.06-1.13x, limited by capacity / Fourier truncation) and Fig. 7, the former Appendix G figure redrawn one column wide (`scaling_law_col` -> `fig_scaling_col`, panels stacked). Appendix G keeps its table and text and points to Fig. 7. The solver figure is now also one column wide (`solver(..., column=True)` -> `fig_solver_main_col`, Ra 1e6 above 1e8) so the floats keep pace with the text. Section 2's list now has four main-text measures (a-d) and five summarised (e-i); Section 3.4's pointer goes to Section 3.2.
  * Layout: p6 Table 5, Figs. 5-6; p7 Figs. 7 (limits) and 8 (solver), Sections 3.3-3.4; p8 Table 6, Fig. 9 (noise), Section 4 starts; References from p9. 31 pages, no undefined references. Backup before: scratchpad `final_acl_before_scaling_main.tex`.
* 2026-12-08: `reports/final_acl.tex`, appendix rewritten (owner: no repeats of the main text or within itself, concise, tidy composition). Backup before: scratchpad `final_acl_before_appendix_rewrite.tex`.
  * Set in one column (`\onecolumn` after `\appendix`; `float` package), every float `[!htbp]` next to its text; the per-section `\clearpage`s removed. Main text stays two-column. Report 31 -> 23 pages (appendix pp. 10-21), no undefined references or overfull lines.
  * Removed as repeats of the main text: the reversal table `tab:headline` (main Table 4 covers it; Section 2 now points there), the noise figure `fig:noise` (panel a = main Fig. 9; rollout numbers kept in text, table kept), the AViT snapshots (main Fig. 2), the solver's Ra = 1e6 / 1e8 panels and their paragraphs (main Fig. 8 and Section 3.3), `tab:time` (same content as `fig:time` and `tab:resources`), the Ra = 1e10 released-snapshot figure (one sentence instead), the paper-protocol column of `tab:released_tfno` (in Table 2), and repeated prose (onset definition, solver motivation, storage story in E.7, whole-project compute line, "points" paragraph).
  * New appendix-only figure versions in `scripts/final_figures.py`: `avit_fix(rollouts_only=True)` -> `fig_avit_fix_rollouts` (rollout error and survival only) and `solver(appendix=True)` -> `fig_solver_app` (Ra = 1e10 panel and the cost panel for all regimes).
  * Structure: intro line listing A-I; A physical system; B code errors (B.1 TFNO with a one-column table and the Ra 1e8 snapshots, B.2 AViT with table and rollout figure); C recipe (one paragraph + curves + software; tables); D metric (units table, onset threshold, inference timing); E further measurements (E.1-E.7, each a short paragraph and its float); F solver (design, Ra 1e10 and limitation, other models; table, figure); G what limits each model (table, per-model notes, caveats); H resource accounting (timer, storage; compute table, loader and GPU-time figures); I issues (three short groups).
* 2026-12-08: `reports/final_acl.tex`, appendix prose and captions shortened (owner: still too dense): prose 2,366 -> 1,763 words, captions 1,101 -> 857; every table and figure unchanged. Dropped as secondary: the released checkpoints' step-1/12 numbers and Ra = 1e10 values (B.1), why more data helped AViT as released, the seed sentence (in the main text), the validation-threshold counterfactual and inference-timing counts (D), the released CNextU-Net's per-Ra lead (E.2), the second-rise size (E.3), the Nu-Ra scaling-law remark (E.5), the all-window noise ratios (E.6), batch-64 numbers repeated from the table (E.7), the 45-hour solver estimate and the released / TFNO-cheaper solver matches (F), the CNextU-Net memory caveat (G), the crash-resume clock detail (H). 21 pages, no undefined references or overfull lines. Backup: scratchpad `final_acl_before_appendix_trim.tex`.
* 2026-12-08: `reports/final_acl.tex`, Sec. 3.3 "Robustness to Input Noise": opening sentence rewritten (owner) to link the motivation to the method and define sigma: the initial frames would in practice come from measurements, so Gaussian noise was added to the four input frames of the four-hour models (no retraining), with sigma from 1% to 20% of each field's training standard deviation (normalised units, `src/rbbench/noise.py`). A longer first wording pushed Section 4 so the owner's \newpage before Future Work left a near-empty page; the tightened sentence keeps 21 pages.
* 2026-12-08: `reports/final_acl.tex`, Table 6 (`tab:choice`) "Trade-off and evidence" column shortened and written as full sentences (owner). Dropped as secondary: AViT's ratio to the released model and the learning-rate note (row 1), TFNO's 8-15% training gain (row 3), the released CNextU-Net's lead from Ra 1e8 (row 5), TFNO's small training gain and one-hour instability (row 7), AViT's six-times optimizer steps (row 8). Row 4 now says "0.017-0.037 on the other fields" (it read "for the others", which suggested other models). 21 pages, clean build.
* 2026-12-08: `reports/final_acl.tex`, Table 6 (`tab:choice`): the eight parenthetical appendix/section pointers ("(App. ...)", "(Sec. 3.3)") commented out in place with `%` (owner); the "(Table 5)" pointer in the first row kept. 21 pages, clean build.
* 2026-12-08: `reports/final_acl.tex`, Table 6 (`tab:choice`) rows reordered (owner): accurate and stable, convolutional alternative, little data or time, noisy inputs, fastest single forecast, strongly turbulent flow, then least memory, every field, energy across scales, heat transport (least memory moved up after the owner's follow-up). Row texts unchanged; 21 pages, clean build.
* 2026-12-08: `reports/final_acl.tex`, appendix (owner): (1) the learning-rate search table (`tab:lr`) replaced by a one-column line chart `fig_lr_search` (`scripts/final_figures.py` `lr_search`, from `outputs/lr_search/lr_search.csv`: validation VRMSE after 20 min against the learning rate, one line per model, best value labelled; AViT in the grey "AViT as released" style), label `fig:lr`, shown at half the line width; the recipe paragraph points to it. (2) The data-loader figure (`fig:loader`) removed; Appendix H's Storage paragraph now says it in words (about 98 samples per second into one node with 5-22 min stalls, against about 116 and 330 per second for TFNO and AViT). `fig_loader.pdf` stays in `reports/figures/final/` (backup slides). 21 pages, clean build.
* 2026-12-08: `reports/final_acl.tex`, Appendix C: the learning-rate chart (`fig:lr`) removed again (owner); the recipe paragraph now states the search in words (rates 1e-4, 5e-4, 1e-3; error falls with the rate for every model, so 1e-3 for all; validation VRMSE 0.841 / 0.469 / 0.408 CNextU-Net, 0.603 / 0.358 / 0.302 TFNO, 0.646 / 0.332 / 0.257 AViT as released). `lr_search` stays in `scripts/final_figures.py`; `fig_lr_search` is unused by the report. 21 pages, clean build.
* 2026-12-08: `reports/final_acl.tex`, abstract set across the full text width above both columns (owner: too narrow, ACL format not required): `\twocolumn[{...}]` holds a centred "Abstract" heading and the text, replacing acl.sty's `abstract` environment (one column, 0.6 cm margins each side). Text unchanged; it now takes about a third of page 1. 21 pages. The only overfull box (6.6 pt) is the owner's `width=1.03\columnwidth` on the snapshot figure.
* 2026-12-08: `reports/final_acl.tex`, abstract back in the left column (owner did not like the full-width version), but with side margins of 0.15 cm instead of acl.sty's 0.6 cm: the `abstract` environment is redefined in the preamble (same heading and font as acl.sty; acl.sty unchanged). 21 pages; the only overfull box is still the snapshot figure's 1.03\columnwidth.
* 2026-12-08: `reports/final_acl.tex`, snapshot figure (`fig:snapshots`) caption expanded (owner): the trajectory and start (developed convection), the row order, that each model is fed its own predictions for 30 steps, the colour meaning and wall, and what each row shows (AViT plumes in place, CNextU-Net right shape but some shifted, TFNO blurred with a spurious warm bottom layer, as in "What the Predictions Look Like"). 21 pages.
* 2026-12-08: `reports/final_acl.tex`, snapshot figure (`fig:snapshots`) caption expanded (owner): trajectory and start (developed convection), row order, each model fed its own predictions, colour meaning, and what each row shows (AViT plumes in place, CNextU-Net shifts some, TFNO blurred with a spurious warm bottom layer). A longer 11-line first draft pushed the figure and Figs. 7-8 a page later: with figure and figure* kept in number order, Fig. 6 must sit under Fig. 5 on its page, where only about 6 caption lines fit. Final caption is 4 lines and the figure is 0.9\columnwidth (was 1.03, which also overfilled the column), so the page layout is the same as before and the build has no overfull boxes. 21 pages.
* 2026-12-08: `reports/final_acl.tex`, References set in one column like the appendix (owner): `\onecolumn` before the bibliography, so they start on a new page (p. 9, about half a page) after the two-column main text; the appendix follows on p. 10. 21 pages.
* 2026-12-08: `reports/final_acl.tex` references checked (owner): the local `.bbl` was stale and still printed three references whose citations had been commented out (Angelopoulos et al., Gilleland et al., Lakshminarayanan et al.); BibTeX rerun, now 14 references, each cited at least once in the text, no undefined citations. `final_acl.bib` still holds 9 uncited entries (not printed). 21 pages.
* 2026-12-08: `reports/final_acl.bib` pruned to the 14 entries the report cites (owner): removed angelopoulos2021gentle, brandstetter2022mp, gilleland2009verification, gneiting2007scoring, hamill2001rank, lakshminarayanan2017ensembles, mccabe2023stability, muennighoff2023dataconstrained, seitzer2022pitfalls. Some commented-out lines in the .tex still cite them; uncommenting those needs the entries back (backup: scratchpad `final_acl_before_prune.bib`). BibTeX clean, 21 pages.
* 2026-12-08: `reports/final_acl.bib` restored to all 23 entries and `\nocite{*}` added before the bibliography (owner: list the consulted works too), so the References show the 14 cited works and the 9 uncited ones (Angelopoulos, Brandstetter, Gilleland, Gneiting & Raftery, Hamill, Lakshminarayanan, McCabe 2023, Muennighoff, Seitzer). 21 pages, BibTeX clean.
* 2026-12-08: `reports/final_acl.tex`, Appendix B.1 table (`tab:released_tfno`) split into separate columns (owner): one-step VRMSE all windows / onset / developed and frame-0 rollout steps 6-12 / 13-30, under two-line group headings (physical fields; paper protocol); caption shortened accordingly. Same numbers; 21 pages.
* 2026-12-08: `reports/final_acl.tex`, Appendix B.1 table (`tab:released_tfno`) set at body-text size (`\small` removed; owner). 21 pages.
* 2026-12-08: `reports/final_acl.tex`, `tab:released_tfno` text at 10.5 pt (owner: body size too big, `\small` too small). 21 pages.
* 2026-12-08: `reports/final_acl.tex`, more white space around Eq. (1) (display skips, including the short-line skips, 14 pt instead of acl.sty's 7 pt, set just before the equation) and around Table 7 (`\vspace` 8 pt above, 4 pt below inside the float) (owner). Appendix C now starts on the next page; 21 pages.
* 2026-12-08: `reports/final_acl.tex`, Appendix I (Encountered Issues) rewritten as explanatory prose (owner): an opening paragraph (infrastructure raised cost, not results; data, precision and code issues resolved before the reported runs), then three paragraphs (computing infrastructure; data and numerical precision; The Well's code and the solver), each saying what happened, its effect and how it was handled. Same facts; the (1)-(8) numbering dropped. 21 pages.
* 2026-12-11: final-submission requirements (deadline 2026-12-13; at most 8 pages of main text, template as provided,
  check-in response, AI statement, README with data sources). `reports/final_acl.tex`:
  * Template restored: captions back to acl.sty's 10 pt (were 9 pt) and the abstract back to acl.sty's own margins
    (the 0.15 cm override removed).
  * Motivation added: one sentence opening the abstract and a "Why It Matters" paragraph in the Introduction
    (networks forecast in under 0.25 s once trained; data and GPU time are scarce in science; The Well compares
    families at one large budget).
  * New unnumbered sections after Future Work: "Response to the Check-in Feedback" (the professors' five answers and
    where each is carried out) and "Use of AI Tools" (Claude Code; wording for the owner to confirm).
  * The main text now runs into page 9 (Figs. 8-9 and the two new sections), so about 0.8 page must be cut; the owner
    will shorten the abstract, and the rest is open.
  * README: data and checkpoint sources (The Well download, Hugging Face pins), one-GPU commands for the main
    experiments, pdfLaTeX build, slides. Slides and the UCI logo added to git; Q&A notes and beamer by-products
    ignored.
* 2026-12-11: `reports/final_acl.tex`, Table 2 (`tab:released`, pipeline check) is now one column wide (owner):
  columns Model, one-step VRMSE ours / paper, rollout VRMSE steps 6-12 / 13-30 (ours). The published rollout column
  (">10" for both) is dropped; the caption says the paper states only that both windows exceed 10, which our values
  replicate, and defines the rollout windows (mean over steps of a 30-step rollout from frame 0, paper protocol).
  It sits at the top of page 3, left column; the main text still runs into page 9.
* 2026-12-11: `reports/final_acl.tex`, Table 2 (`tab:released`): rollout columns now Ours / Paper for steps 6-12 only
  (36 and 142 against the paper's ">10"); the 13-30 column and the caption's ">10" sentence removed (owner: tidy
  caption). Caption: "Rollout: mean VRMSE over steps 6-12 of a 30-step rollout from frame 0".
* 2026-12-11: `reports/final_acl.tex`, abstract shortened from ~330 to ~190 words (owner): motivation, setup and the
  evaluation angles in two sentences, then findings (1) The Well's two code errors, (2) corrected AViT best (every
  field, heat transport 5-7%, least memory; lead narrows in turbulent flow), CNextU-Net second and most robust to
  noise, TFNO fastest single forecast but least accurate, (3) 4 h vs 1 h up to 35% against 3-5% for 10x data. The
  vague finding (4) and the "1.6 times to 5-7%" detail dropped (both in Table 6). The text now ends on page 8, but
  Figs. 8 (solver) and 9 (noise) still float onto page 9.
* 2026-12-11: `reports/final_acl.tex` regrouped by significance (owner; groups A/B/C in
  `docs/measurements_and_findings.md`). Backup before: scratchpad `final_acl_before_findings_regroup.tex`.
  * Abstract: findings (1) The Well's two code errors (TFNO without Fourier layers yet matching its score; AViT least
    -> most stable when corrected), (2) corrected AViT best, on 10% beating the others on 100%, (3) training time over
    data, (4) onset dominates all-window means, (5) solver at Ra 1e6 / 1e8, (6) use cases: CNextU-Net noise, TFNO
    fastest single forecast. Heat transport and the pipeline reproduction no longer in it.
  * Sec. 3.1 retitled "Errors in The Well's Code": the pipeline check and Table 2 (`tab:released`) moved to the start
    of Appendix B (retitled "The Well's Released Checkpoints and Code"), together with the released CNextU-Net's
    one-step-vs-rollout contrast (removed from Rollouts). The onset paragraph now carries the 96% paper-protocol share.
  * Sec. 3.2 one-step paragraph adds AViT-on-10% beating the others on 100% and the Rayleigh-number result (lead 1.6x
    -> 5-7%); the seed sentence moved to Appendix C ("Seeds"). Section 2's measure list re-lettered: main text (a)
    onset, (b) Rayleigh number, (c) limits, (d) solver, (e) noise; appendix (f)-(i) per field, spectrum, heat
    transport, cost.
  * Table 5 (`tab:choice`): rows for memory, every field, spectrum and heat transport removed; CNextU-Net row without
    cost numbers; TFNO row gives all three forecast times (133-135 / 167-170 / 248 ms). Sec. 3.4 "Beyond Model Choice"
    keeps the limits and the solver (corrected: at Ra 1e8 only the full grid matches AViT, not a coarse grid).
  * Layout: the "what limits" figure moved to Appendix G (full-width `fig_scaling.pdf`; main text cites "Appendix
    Fig."); the snapshot, solver and noise figures are defined after the rollouts figure with `[!tb]`. Main text now
    ends on page 8 (Sec. 4, check-in response and AI statement), References from page 9; 22 pages, no overfull
    boxes or undefined references. Typo "mote" in Appendix G fixed.
* 2026-12-11: `reports/final_acl.tex`, final-submission gaps closed (owner; the cover page stays):
  * Section 3.2 gains "Heat Transport" (Nusselt median error AViT 5-7%, TFNO 20-21%, CNextU-Net 49%, released
    CNextU-Net about twice the true heat; CNextU-Net second in VRMSE but last in heat transport), so a physical metric
    sits beside the pointwise error in the main text.
  * Section 3.4 gains "What Did Not Work" (a)-(e): more data helped little; TFNO least accurate (Fourier truncation);
    no model beats persistence during onset (velocity); a coarse solver beats every network at Ra 1e6; TFNO 100% after
    one hour keeps 21-25% of rollouts below VRMSE 1 against 53-67% at 10% (cause not found). "Beyond Model Choice"
    removed (its two points repeat Sections 3.2, 3.3 and this paragraph).
  * Table 4 (rollouts) caption gives the seed spread: std at most 0.014 at step 30 from frames 80 / 140 (up to 0.38
    from frame 20) and 0.04 in the fraction below VRMSE 1 (`outputs/findings/fraction_comparison.csv`).
  * Footnote with the repository link on the Introduction's first sentence. Check-in response tightened.
  * Main text still ends on page 8 (References from page 9); 22 pages, no overfull boxes or undefined references.
* 2026-12-11: `reports/final_acl.tex`, References back in two columns as in the ACL template (owner): the `\onecolumn`
  before the bibliography removed, so they follow the AI statement at the bottom of page 8 and fill page 9; the
  appendix still switches to one column on a new page. 22 pages, clean build.
* 2026-12-11: `reports/final_acl.tex`, every appendix mention in the main text now says what the appendix holds (owner),
  e.g. "(Appendix B.1 names the commits that introduced and fixed it)", "(Appendix F gives its setup, grids and cost)",
  "(Appendix G varies data and training time one at a time)"; the check-in response's pointers too. The bare
  "(Appendix B.2)." after the snapshot paragraph became a sentence pointing to Fig. 2. To keep the main text within 8
  pages: Section 2's opening sentence removed, the Section 3.2 and one-step intros condensed, the Future Work opening
  shortened; a missing full stop in Rollouts fixed. 22 pages, References from page 9, clean build.
* 2026-12-11: `reports/final_acl.tex`, readability pass over the whole report (owner): every paragraph and caption
  rewritten in full sentences, without colons or semicolons used to compress text and without sentence fragments
  (e.g. the Models paragraph, the "Four-hours" / "One-hour" run-in labels in Rollouts, "computes following", the
  Table 5 cells). Same content and numbers, plus a definition of the VRMSE symbols and the note that predicting the
  spatial mean scores about 1. Two inconsistencies corrected: the abstract's solver cost at Ra 1e8 ("3,000 times its
  cost" mixed wall time with the cost used at Ra 1e6; now about 95 times its cost per forecast, 0.142 vs 0.0015 SU;
  Section 3.3 gives both), and Table 5's AViT lead over CNextU-Net (11--13% below, not 13--15%). Heat transport now
  listed among the main-text measures in Section 2. Not shortened for the page limit (owner will): 24 pages, main
  text ends on page 9 (Table 5, check-in response, AI statement), clean build. Backup: scratchpad
  `final_acl_before_readability.tex`.
* 2026-12-11: `reports/final_acl.tex`, Fig. 2 (`fig:avitmain`, AViT as released vs corrected) placed `[t]` instead of
  `[b]` (owner): it moves from the bottom of page 5 to the top of page 4, right after Section 3.1. Side effects: page 7
  now holds Figs. 6-8 (2.5 pt float overrun, not visible) and the report is 24 pages instead of 23; the main text
  still ends on page 9.
* 2026-12-11: `reports/final_acl.tex`, main-text claims now show their evidence instead of only pointing to an appendix
  (owner). Numbers in `docs/report_notes.md` (end of section 22a).
  * The onset cut: Table 4 (`tab:onsetsplit`) gains developed columns for cuts at 25% and 50% of the developed kinetic
    energy and at frame 50 (at most 5% change, same ranking).
  * New one-column Table 3 (`tab:rayleigh`): developed one-step VRMSE per Rayleigh number at 100% / 4 h, and the
    CNextU-Net / AViT ratio (1.67 -> 1.06). The text, Table 7 and Appendix E.2 now say 1.6-1.7 -> 5-6% (seed means;
    "5-7%" was the looser per-seed range).
  * "Not limited by data": points to Fig. 4a (flat across data fractions; 1 h and 4 h far apart for CNextU-Net and
    AViT) and to the "what limits" table, moved from Appendix G into Section 3.2 as one-column Table 6
    (`tab:scalinglaw`).
  * Table 2 (`tab:test`) gains the released TFNO and AViT-as-released rows, and the caption gives the published
    0.670 / 0.657. Table 5 (`tab:rollout`) gains an AViT-as-released row and a Nusselt median-error column.
  * Inline numbers replace pointers for the solver at Ra 1e10 (full grid 1.2-1.8x less accurate), CNextU-Net's
    training memory (61 / 49 / 9 GB) and the onset velocity / buoyancy errors.
  * A missing full stop after "mostly measure onset" was fixed; it had been lost in a commented-out line.
  * Main text now ends on page 10 (was 9); 24 pages, no undefined references. The only overfull box is the
    invisible 2.5 pt float overrun on page 7. Backup: scratchpad `final_acl_before_evidence.tex`.
* 2026-12-11: `reports/final_acl.tex`, the Rayleigh-number analysis is no longer a significant finding (owner).
  * Moved to Appendix E.2: the per-Ra table (`tab:rayleigh`, now Table 13, under E.2's paragraph).
  * Removed from the main text:
    * the one-step paragraph's sentences on the narrowing lead;
    * the "Strongly turbulent flow" row of the use-case table (`tab:choice`);
    * Section 2's main-text measure.
  * Section 2 and the Appendix E intro now list it among the four appendix measures. The abstract had no
    Rayleigh-number finding.
  * Main text ends on page 9 (AI statement), References on page 10; 24 pages, clean build apart from the invisible
    2.5 pt float overrun on page 7.
  * The slides' takeaway still mentions the narrowing lead. Backup: scratchpad `final_acl_before_rayleigh_move.tex`.
* 2026-12-11: final presentation brought in line with the report's Rayleigh-number move (owner: minimal changes, slides
  already presented).
  * Takeaway 1 no longer says AViT's lead narrows in turbulent flow, and neither does its speaker note.
  * The Rayleigh backup slide now gives the lead as 1.6-1.7x -> 5-6% (seed means, as the report's Appendix E.2).
  * Committed together with the owner's own uncommitted slide edits:
    * subtitle "Convolutional, Neural Operator and Attention Models Compared";
    * "Released (12H/H100)" bullet;
    * the main-result caption commented out;
    * new layouts of the trajectory and rollouts backups.
  * The trajectory backup has an 11.7 pt vertical overflow, which is not visible; the 2.3 pt one on the AViT backup
    remains. 27 pages.
* 2026-12-11: `reports/final_acl.tex`, main-text captions shortened (owner): 12 captions, 920 -> 462 words.
  * Table 1 (`tab:models`), Table 6 (`tab:choice`, already short) and the appendix captions are unchanged.
  * Each caption keeps:
    * what is plotted, with its data and budget;
    * the bold rule and the footnote symbols;
    * the published values in Table 2;
    * the seed spread in Table 4;
    * a one-line reading of the snapshots.
  * Dropped as said elsewhere: definitions in Section 2 (onset cut, AViT as released), encodings shown by the legends
    and panel titles, the solver at Ra 1e10, appendix pointers, and the 10% models in Fig. 3.
  * 24 pages, no overfull boxes or undefined references. The main text still ends on page 9 (Table 6 and the AI
    statement). Backup: scratchpad `final_acl_before_captions.tex`.
* 2026-12-11: `reports/final_acl.tex`, appendix shortened (owner): prose 2,536 -> 2,158 words, captions 1,176 -> 818
  (all 22 shortened, same rules as the main text). Every analysis, setting and finding of our own is kept.
  * Removed as found in The Well:
    * Appendix A's Ra / Pr equation with its symbols, the air / water Prandtl numbers, and the dataset's initial
      amplitudes and noise seeds;
    * Appendix C's activation row and the paper's learning-rate grid;
    * Appendix F's sentence on how the data were generated;
    * Appendix G's scaling-law background.
  * Appendix A is now "Data Details": subset sizes and the vertical-grid finding, with how we identified the nodes.
    The main text's Physical System paragraph now cites The Well for the definitions of Ra and Pr.
  * Removed as repeats:
    * the appendices intro's list (the contents page lists them);
    * the AViT noise numbers in B.2 (in Table 9);
    * Appendix I's storage and vertical-grid details (now pointers to Appendices H and A).
  * 23 pages (was 24), clean build. The main text is unchanged apart from that sentence. Backup: scratchpad
    `final_acl_before_appendix_cut.tex`.
* 2026-12-11: `reports/final_acl.tex`, main text within 8 pages (owner chose items 1-7 of the proposal, and Fig. 2
  without its true-flow panel). The main text now ends on page 8 (Table 6, Limitations and Future Work, the check-in
  response and the AI statement), and the References start on page 9; 22 pages, clean build.
  * Edits:
    1. "What Did Not Work" keeps only the onset velocity / buoyancy point and TFNO's one-hour instability, and names
       the three negatives already reported in Sections 3.2-3.3.
    2. Introduction: "Study objective" is two sentences (task and rollouts), and "Physical system" is one paragraph.
    3. Section 2's "Additional Measures" is three sentences.
    4. Abstract 249 -> 223 words: no "least stable" clause, and findings (2) and (6) condensed.
    5. Check-in response condensed.
    6. Section 3.2's preview paragraph removed.
    7. Future Work in two sentences.
  * Fig. 2 (`fig_avit_main`, `final_figures.avit_main`) shows only AViT as released and the corrected AViT, still on
    the true field's colour range. Its caption points to Fig. 6 for the true flow, and it now sits at the top of page
    3 beside Section 3.1. The slides do not use this figure.
  * Backup: scratchpad `final_acl_before_8pages.tex`.
* 2026-12-11: `reports/final_acl.tex`, three gaps from the check against the professors' expectations closed (owner chose
  items 1, 3 and 4; no Conclusion section added). The main text still ends on page 8; 22 pages, clean build.
  * Check-in response, answer (1): it now says the solver is matched against AViT (Section 3.3) and against
    CNextU-Net, the model the professors named, in Appendix F (the 128x32 and 256x64 grids at Ra 1e6 and 1e8).
  * Reproducibility: Training says each field is normalised by The Well's training-split mean and standard deviation
    (D4), and Data says the 10% subset is listed in the repository (`tasks/subset_10.json`).
  * Heat Transport gives the result per Rayleigh number: AViT within 6% up to Ra 1e9, 16-20% too little heat at 1e10.
  * To stay within 8 pages, with the same content:
    * the check-in paragraph was tightened;
    * four paragraph endings were shortened, among them TFNO's one-hour instability, whose "in both seeds" stays in
      What Did Not Work.
  * The References contents entry is now added right after acl.sty's heading (an `etoolbox` patch in the preamble;
    acl.sty unchanged). Otherwise it recorded page 8 when the main text filled page 8 exactly.
  * Backup: scratchpad `final_acl_before_checkin_fixes.tex`.
* 2026-12-11: `reports/final_acl.tex`, check-in response answer (4) explained (owner): the onset cut is set
  dynamically for each trajectory instead of at a fixed frame 50, at the first frame where its kinetic energy reaches
  10% of its developed level (Section 2). The frame-50 cut is kept as a check in Table 3 and changes no ranking.
  To stay within 8 pages, three sentence endings were shortened with the same content: "as discussed below" dropped
  (Section 3.2), "at a given accuracy" (Introduction), "so errors accumulate" (Rollouts). 22 pages, clean build,
  main text ends on page 8. Backup: scratchpad `final_acl_before_onset_answer.tex`.
* 2026-12-11: `reports/final_acl.tex`, Section 4 renamed "Closing Remarks" (was "Limitations and Future Work";
  owner asked for a better-fitting name). Since the owner's edit made "Response to the Check-in Feedback" and "Use
  of AI Tools" its unnumbered subsections, the section holds all four parts. Their contents entries are now
  subsection-level, aligned with the numbered subsection titles (`\numberline{}`). 22 pages, clean build, main text
  ends on page 8.
* 2026-12-11: `reports/final_acl.tex`, Appendix A "Data Details" removed (owner); the appendices are now A-H (The
  Well's code A, recipe B, metrics C, further measurements D, solver E, what limits each model F, resources G, issues
  H). Its only reference, in Encountered Issues, became a self-contained sentence: the files store an evenly spaced
  placeholder for y, the values lie on Chebyshev-Gauss nodes, used for the spectrum and Nusselt number. The subset
  sizes (29 / 294 GB) and how the nodes were identified are no longer in the report. README's pointer for AViT as
  released corrected to Appendix A.2 (it said C). Committed with the owner's uncommitted edits (abstract and
  Introduction wording; Section 4 back to "Limitations and Future Work" with its contents entries as before). With
  the owner's longer abstract the main text now runs about 5 lines onto page 9 (end of the AI statement); 22 pages,
  no undefined references. The slides' backup index still names the old appendix letters (App. B, C, E, F, G).
* 2026-12-11: README shortened (owner) from 237 to 134 lines, with the professors' code requirements first: where to get
  the data and checkpoints, setup, and how to run the main experiments (training, evaluation, pipeline check,
  references, input-noise robustness through `eval-uq`, the Dedalus solver), then tables, figures and the report,
  the HPC3 runbook pointer, tests and a short layout. Dropped as covered by the report or `--help`: the study summary,
  findings, compute totals, the command table and the reference numbers. Slides left unchanged (owner): their backup
  index is consistent within the deck.
* 2026-12-11: owner's edit committed: the appendices' one-line intro ("The appendices give details of the main text
  and analyses not shown there.") removed. PDF rebuilt: 22 pages, no overfull boxes or undefined references.
* 2026-12-11: `fig_nusselt` (Appendix D.5, predicted against true rollout-averaged Nusselt number) redrawn without the
  vertical bars for the middle 50% of rollouts (owner): `final_figures.nusselt` plots the medians only; the truth line
  and its band are unchanged. Caption: "Points show the median over the rollouts at each Rayleigh number." The
  slides use this figure (thumbnail and heat-transport backup) but were not rebuilt (owner: slides stay as presented).
  Committed with the owner's uncommitted report edits (section titles "Findings and Conclusion", "Discussion and
  Future Directions"). 22 pages; the main text still runs about 5 lines onto page 9.
* 2026-12-11: `reports/final_acl.tex`, Table 5 (`tab:scalinglaw`, what limits each model) simplified (owner): one number
  per cell at 100% data, without the 10%/100% pairs and the dagger. Columns: 10x more data (-8 / -5 / -12%), 4 h instead
  of 1 h (-53 / -23 / -45%), validation / training loss (1.21 / 1.06 / 1.16), limited by (training / capacity /
  training). The caption names 100% data and four hours and says TFNO's and AViT's one-hour losses are checkpoints of
  their four-hour runs. The "Limits of Each Model" paragraph quotes the table's ratios, 1.16-1.21 and 1.06, with the
  10% values in parentheses (1.45-1.47 and 1.13). Its 5-12% and 23-53% ranges still hold. Committed with the owner's
  uncommitted edits (snapshot caption, section title, figure width). 22 pages; the main text ends on page 8 again.
* 2026-12-11: `reports/final_acl.tex`, Table 5 (`tab:scalinglaw`) moved to the top of the left column (owner). It is now
  defined just before the snapshot figure, so it sits at the top of page 6's left column, above the "Limits of Each
  Model" paragraph. The snapshot figure (Fig. 6) moves to the top of the right column (the owner's earlier,
  interrupted request). Page 7 (Figs. 7-8, Sections 3.3-3.4) is unchanged. 22 pages, clean build, main text ends on
  page 8. Committed with the owner's edits (Table 5 caption shortened; a stray "re" after \end{document} removed).
* 2026-12-11: owner reverted the previous move (Table 5 and the snapshot figure back where they were) and asked for
  Table 5 at the top of the left column on its own page, page 7. The solver and noise figures (Figs. 7-8) are now
  defined after Table 5, at the end of the "Limits of Each Model" paragraph, so the table is queued first. Page 7:
  Table 5 and Fig. 7 in the left column, Fig. 8 at the top of the right column. Page 6 is unchanged; main text ends on
  page 8; 22 pages, clean build.
* 2026-12-11: `reports/final_acl.tex`, the noise figure (Fig. 8, `fig:noisemain`) is now an `[H]` float defined right
  after the "Robustness to Input Noise" paragraph (owner), so it sits between that paragraph and Section 3.4 (page 7,
  right column). Committed with the owner's edits: the solver paragraph shortened (the Ra 1e8 time and break-even
  sentence and the time-step remark now pointed to Appendix E), and `[!b]` for the solver figure. The main text ends
  on page 8 and the References start at the bottom of its right column; 22 pages, clean build.
* 2026-12-11: `reports/final_acl.tex`, Table 6 (`tab:choice`) gains a row for abstract finding (5) (owner asked for the
  abstract finding missing from the table): "Mild convection (Ra = 1e6)", best choice "Numerical solver". The
  evidence: the 128x32 grid matches AViT, is 99 times more accurate after 30 steps and costs about three times as much
  per forecast; at Ra 1e8 only the full grid matches, at about 95 times the cost. Since the solver is not one of the
  three networks, the column "Best of the Three" became "Best Choice" and the caption says "model or solver".
  Findings (1) (the attention error, in row 1) and (3) (onset) are about the benchmark and the reporting, not model
  choice, so they have no row. The main text ends at the bottom of page 8; 22 pages, clean build.
* 2026-12-11: `reports/final_acl.tex`, Table 6 (`tab:choice`) simplified to one row per family plus the numerical solver
  (owner), with columns Model, Advantage, and Evidence and Trade-off:
  * AViT: most accurate and stable, even with little data or training time;
  * CNextU-Net: most robust to noisy inputs;
  * TFNO: fastest single forecast;
  * numerical solver: most accurate in mild convection (Ra 1e6).
  The "convolutional alternative" and "little data or time" rows were folded into the CNextU-Net and AViT rows. The
  abstract findings not in the table are now in "Significant Findings": (1) The Well's two code errors, (4) training
  time over data (up to 35% against 3-5%) and (3) onset (61-87% of each network's all-window mean; report the phases
  separately). Also fixed a stray hyphen ("onward-.") in the onset paragraph. Main text ends at the bottom of page 8;
  22 pages, clean build.
* 2026-12-11: `reports/final_acl.tex`, Fig. 2 (`fig:avitmain`, AViT as released vs corrected) is now an `[H]` float
  right after "The Well's AViT as Released" paragraph, so it sits between that paragraph and Section 3.2 (page 3,
  right column) (owner). Committed with the owner's edits: the abstract rewritten (with Ra = 1e10 in finding 6) and
  Section 3.1's two paragraphs shortened. The main text ends on page 8; 22 pages, clean build. Wording left for the
  owner: "matches to AViT's performance" and "that are CNextU-Net" (abstract); a missing full stop and verb in
  "Table 2) Details of pipeline check described in Appendix A" (Section 3.1).
* 2026-12-11: `reports/final_acl.tex`, wording fixes (owner).
  * Abstract: "namely CNextU-Net, TFNO and AViT"; "not even the full grid matches AViT".
  * Section 3.1: "Table 2). Appendix A describes the pipeline check."
  * Section 3.2: a missing full stop before the spectra sentence, "Additionally", and "Appendix G".
  * Finding (4), in the abstract and Significant Findings, now names developed convection. Its 35% and 3-5% are
    developed-convection numbers; over all windows four hours instead of one lower CNextU-Net's error by 81%.
  * Impact of More Data: the 1.32 -> 1.28 sentence shortened with the same numbers, to keep 8 pages.
  * Checked every abstract finding against Sections 3.1-3.4; notes in the reply. Main text ends on page 8; 22 pages,
    clean build.
* 2026-12-11: `reports/final_acl.tex` (owner):
  * Section 3.3: after the Ra 1e10 solver result, a sentence says our solver's time step is up to 128 times larger
    than the data generator's, which may contribute.
  * Table 6's solver row now ends with Ra 1e10 ("not even the full grid matches AViT"), as in the abstract, instead of
    Ra 1e8.
  * The owner's save had undone the previous commit's wording fixes (stale editor buffer), so they were re-applied:
    namely, matches AViT, "Table 2). Appendix A describes...", the full stop before the spectra sentence,
    Additionally, Appendix G, finding (4) in developed convection, and the shorter 1.32 -> 1.28 sentence.
  * Committed with the owner's own edits: Heat Transport points to Appendix D.5 instead of the per-Ra sentence;
    Table 6 CNextU-Net row shortened; "What Did Not Work" renamed "Beyond Successful Results" with item (b) commented
    out; the AI statement edited; two \newpage.
  * With the owner's \newpage before the check-in response, that response and the AI statement are on page 9; the owner
    will recover the space. 23 pages, clean build.
* 2026-12-11: `reports/final_acl.tex`, two wording slips in the owner's new text fixed (owner): Heat Transport "a
  detailed comparison of the Nusselt-number predictions at each Rayleigh number", Table 6 "It is the slowest to run".
  Committed with the owner's edit that comments out the Section 3.3 solver time-step sentence again and names the
  CNextU-Net and TFNO matches in the Appendix E pointer. 23 pages, clean build.
* 2026-12-11: owner's edits committed. Heat Transport now reads "In our experiments, CNextU-Net ranks second in terms of
  VRMSE but last in heat-transport accuracy". The Section 3.3 Appendix E pointer is shortened to "More details are in
  Appendix E". One \newpage was removed. PDF rebuilt: 22 pages, clean build, and the main text ends on page 8.
* 2026-12-11: `reports/final_acl.tex`, final language and consistency review (owner chose every item except 5, 7, 9,
  10, 17, 23, 27 and 30 of the list). Committed with the owner's own edits: the Encountered Issues appendix and the
  inference-time line commented out, the solver-table caption shortened, "Negative Results", "the network's cost",
  and Appendix D's intro.
  * Errors: a full stop lost to a commented-out line (Models), the solver table's orphaned footnote marker, the Seeds
    sentence (0.008 / 0.002 are seed standard deviations, not differences), 133-248 ms (was 249), and the two SU rates
    explained (32 per GPU-hour, 40 for a job with eight CPU cores).
  * Claims: TFNO's one-hour instability now has its evidence (23% of rollouts below VRMSE 1 against 60% with 10% data,
    seed means); the released checkpoints' example rollout moved from A.2 to A.1; "This matters" -> "This may explain
    part of the gap"; how break-even is computed; Table 5 caption names fraction and budget; field-wise data gain 3-15%
    (TFNO velocity 3%); 83.3 GPU-hours (81.1 paid); AViT "only slightly behind" CNextU-Net at sigma 0.2.
  * Language: stray comma, the Appendix C pointer, the VRMSE-threshold sentence without a semicolon, "reduces" for
    "four hours" and "data" (abstract, Summary of Findings), the AI statement ("The author made every design
    decision, approved every compute request and checked every number"), the repository footnote moved to the
    abstract's setup sentence, "many forecasts, or forecasts in real time", Fig. 6 caption.
  * Style: en dashes in the title and cover, title case for the remaining headings, Section 3.2's "Onset Versus
    Developed Convection", Section 3.4 "Summary of Findings", "Fourier neural operator" in Table 1.
  * 21 pages, main text ends on page 8, no overfull boxes or undefined references. Backup: scratchpad
    `final_acl_before_final_review.tex`.
* 2026-12-11: `reports/final_acl.tex`, solver figures swapped (owner): the main-text Fig. 7 (`fig_solver_main_col`) now
  shows Ra = 1e8 and 1e10 (was 1e6 and 1e8), and the appendix figure (`fig_solver_app`) shows Ra = 1e6 with the cost
  panel (was 1e10). `scripts/final_figures.py`: `solver(regimes=(1e8, 1e10))` for both main variants, the appendix
  filter `r < 1e7`; only the three solver figures were redrawn (the slides' `fig_solver` is unchanged). Text: Fig. 7
  caption "matches AViT, if any"; Section 3.3 points to the appendix figure for Ra = 1e6; Appendix E's Ra = 1e10
  paragraph cites Fig. 7 and a sentence introduces the appendix figure; its caption says Ra = 1e6. Committed with the
  owner's edits (abstract and Introduction reworded, appendix pointers in parentheses, Heat Transport rewritten,
  "Further Results", AI statement). 21 pages, main text ends on page 8, clean build.
* 2026-12-11: `reports/final_acl.tex`, Table 8 (`tab:released_tfno`) set in `\small` like Table 7 (was 10.5 pt) (owner).
  Committed with the owner's edits to the check-in response (pointers out of parentheses). 21 pages, clean build.
* 2026-12-11: `reports/final_acl.tex`, Fig. 10 (`fig_avit_fix_rollouts`, Appendix A.2) redrawn with its two panels at
  equal width (owner): `avit_fix(rollouts_only=True)` uses a 1 x 2 grid (was 2/3 and 1/3), panel (a)'s title at 7.5 pt
  like (b). The slides' `fig_avit_fix` is unchanged. 21 pages, clean build.
* 2026-12-11: `reports/final_acl.tex`, appendix pointers checked (owner): every main-text pointer leads to a section
  that holds what it promises; "every model beats persistence from 17-24 frames before onset" recomputed from Fig. 15(a)'s
  curves (AViT -23/-24, CNextU-Net -21, TFNO -18, released -17). Two wording fixes: check-in (4) "developed level, as
  defined in Section 2", and the spectra pointer without "as well". Committed with the owner's edits (solver setup
  pointer, "In addition to these"). With those edits the AI statement's last two lines spill onto page 9, so the
  References start in page 9's right column and the report is 22 pages; the two fixes alone do not change the layout
  (checked by building without them). Owner to recover the line.
