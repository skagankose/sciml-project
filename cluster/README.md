# HPC3 runbook

This follows the user's HPC3 guide: develop on the Mac, push code through rsync (or git), download data on
HPC3, run every reported job on an A100, and pull compact results back. Every step that spends GPU time is
marked with **[gate]**. Do not run a step past a gate without the owner's approval.

**Partition (owner, 2026-11-21): the class account's paid `gpu` partition only, never `free` or `free-gpu`.**
Every script in `cluster/slurm/` defaults to `--partition=gpu --account=eecs195221_class_gpu`, so the
`-p gpu -A eecs195221_class_gpu` on the commands below is redundant but harmless. Billing: 32 SU per GPU-hour
plus 1 SU per core-hour of wall time. CPU-only jobs (`*_cpu.sbatch`) hold one GPU they do not use (32 + cores
SU/h), so CPU work is packed: the solver runs the 15 rollouts of one grid side by side in one 8-core job. Mentions
of `free` / `free-gpu` below record runs made before 2026-11-21.

Layout on HPC3:

```text
/pub/$USER/projects/well-rb-four-families/   code (pushed from the Mac), outputs/, logs/
/pub/$USER/data/the_well/datasets/rayleigh_benard/   ~367 GB (train 293.6, valid 36.7, test 36.7 GB)
/pub/$USER/conda/envs/well-rb/               conda env
/pub/$USER/.cache/                           pip/matplotlib/torch caches (never $HOME)
```

Free space needed on `/pub/$USER` (1 TB quota):
* 367 GB of data;
* about 0.25 GB per checkpoint × 3 per run × 12 core runs ≈ 9 GB;
* evaluation outputs;
* the environment, about 6 GB.

Check with `df -h /pub/$USER` before downloading.

## 0. Mac (every change)

```bash
source .venv/bin/activate
pytest -q
python -m rbbench smoke --device cpu --synthetic --grid 64 32 --steps 3 --all-models
git add -A && git commit -m "..."
HPC3_USER=<UCInetID> bash cluster/push.sh        # VPN + DUO; uses the hpc3-xfer host
```

The transfer host `hpc3-xfer` accepts only `rsync`/`scp`. Run commands such as `ls`, `mkdir` or `df` through
`ssh hpc3`. Submit every `sbatch` from the project folder: the job scripts use paths relative to it.

## 1. Environment (once)

```bash
ssh hpc3
cd /pub/$USER/projects/well-rb-four-families
mkdir -p logs && sbatch cluster/slurm/setup_cpu.sbatch   # GPU node (idle GPU), ~30 min; writes env/hpc3-*
tail -f $(ls -t logs/rb4-setup-*.out | head -1)          # ends with "done; commit env/hpc3-*"
sbatch cluster/slurm/check.sbatch                        # A100: tests incl. CUDA tests at 512x128, smoke on CUDA
```

The install runs as a batch job because interactive `srun` sessions were too slow to use. `archs []` in its
output is normal on a CPU node. The check job must print `CHECK PASSED` on an A100. Look at its log; `sbatch`
accepting the job proves nothing. Then pull the environment snapshot and commit it on the Mac:
`HPC3_USER=<UCInetID> bash cluster/pull.sh --env && git add env/ && git commit`.

If the install fails with `ChecksumMismatchError` and "actual sha256 e3b0c442…" (the hash of an empty file),
conda's downloads into `/pub` came back empty. `setup_env.sh` now keeps conda's package cache on the node's
local disk, which fixed this on 2026-11-07. Each failed or stopped install also leaves `*.partial` files that
break the next attempt. Remove them, and any half-built env, before resubmitting:

```bash
module load miniconda3/24.9.2 && source ~/.mycondainit-24.9.2
rm -fv /pub/$USER/conda/pkgs/*.partial
conda env remove -n well-rb -y
```

## 2. Data (once; CPU only)

```bash
sbatch --export=ALL,SPLITS="valid test train" cluster/slurm/download_cpu.sbatch   # preemptible; resubmit to resume
# (2026-11-07 it ran on a free CPU node; the script now runs on the class partition, ~34 SU/h)
```

A split counts as done only when `$DATA_ROOT/datasets/rayleigh_benard/rbbench_complete_<split>.json` exists.
That file is written after every registry file matches its remote size, opens in h5py, and is SHA-256 hashed.
Start with `valid test` (37 GB each) if you want to begin the audit early.

## 3. Audit, subsets, cohort (once, on a CPU node)

```bash
source cluster/env.sh
python -m rbbench inspect-dataset --out outputs/audit/dataset_audit.json
python -m rbbench make-subsets --out-dir tasks
```

Read the audit before continuing. It must show:
* splits `train`/`valid`/`test`;
* 1400/175/175 trajectories (expected);
* y on Chebyshev nodes;
* wall values b = 1/0 and u = 0;
* `physics_checks.passed = true`.

If any of these fail, stop and decide; do not loosen tolerances silently.

Then freeze the rollout starts on validation (decisions D15/D16):
1. Edit `eval.rollout_starts` and the thresholds on the Mac and commit.
2. Generate the cohort: `python -m rbbench make-cohort --out tasks/eval_cohort.json`.
3. Pull the generated manifests back with `bash cluster/pull.sh --tasks`, commit them, and push.

## 3b. Pipeline check with released checkpoints **[gate: owner approval of GPU time]**

This needs only verified `valid` and `test` splits; it does not need the audit or the cohort. It evaluates
The Well's released CNextU-Net and TFNO RB checkpoints on our data path and compares their one-step VRMSE with
the published values (decisions D20):

```bash
mkdir -p logs && sbatch cluster/slurm/released_a100.sbatch    # ~30-60 min on one GPU
tail -n 12 $(ls -t logs/rb4-released-*.out | head -1)
```

The log lists, for each model and split:
* our VRMSE;
* the paper-protocol VRMSE next to the published value (decisions D20; the released TFNO runs with the
  forward it was trained with);
* whether ours ≤ published.

It ends with `PIPELINE CHECK PASSED` (ours ≤ published everywhere) or `PIPELINE CHECK: FAILED`. Details are in
`outputs/baselines/released/released_check.json`. Report a failure to the owner before training anything.

## 3c. Replication: our own CNextU-Net and TFNO vs the paper **[gate: owner approval of GPU time]**

Before the study, our training code must produce models at least as good as the paper's (owner, 2026-11-08;
decisions D20). The replication trains each model as long as the paper did, which is not the study's budget:
* 24 h of GPU training time (D24) on one A100, about 14 and 37 epochs. The paper's best checkpoints came at epochs 12
  and 31, which is about 20 h on an A100.
* Checkpoints at 6, 12, 18 and 24 h.
* The paper's learning rates, batch 64 and fp32.
* Its own manifest `tasks/replication.jsonl` (row 0 CNextU-Net, row 1 TFNO), never aggregated with the study.

About 50 GPU-h on `free-gpu` (no SUs), outside the study's ~100 GPU-h.

```bash
sbatch --array=0,1 --time=30:00:00 --export=ALL,MANIFEST=tasks/replication.jsonl cluster/slurm/train_a100.sbatch
```

The two run in parallel when two A100s are free. If one is preempted or reaches its time limit, resubmit
the same command; finished runs skip and the others resume. If `sbatch` rejects `--time=30:00:00`, use the
partition's maximum.

Before training, check that data loading keeps up (D23). This is CPU only, about 10–20 minutes:

```bash
sbatch -p gpu -A eecs195221_class_gpu --gres=gpu:1 -c 16 --mem=64G --time=01:00:00 -J rb4-bench -o logs/%x-%j.out --wrap 'source cluster/env.sh && python -m rbbench bench-data --batch-size 64 --batches 15 --workers 4 8 15 --out outputs/pilots/bench_data.json'
```

When both runs have finished, compare each with the released checkpoint scored identically (step 3b):

```bash
sbatch --array=0,1 --export=ALL,MANIFEST=tasks/replication.jsonl,LABEL=24h cluster/slurm/paper_compare_a100.sbatch
tail -n 5 logs/rb4-paper-*_0.out logs/rb4-paper-*_1.out
```

* The run must be at least as good on valid and test, in physical and in normalised units.
* The published values are printed for context.
* Each log ends with `AT LEAST AS GOOD AS THE PAPER'S MODEL` or `WORSE THAN THE PAPER'S MODEL`. The result is
  in `outputs/runs/<run_id>/evaluations/paper_compare_24h.json`.
* The paper chose its checkpoint on validation. `LABEL=12h` or `18h` scores the earlier checkpoints, if
  validation is needed to choose one.

## 4a. Learning-rate search and pilot timings **[approved by the owner, 2026-11-08]**

Nine runs (3 models × 1e-4, 5e-4, 1e-3), 20 min of GPU time each on the 10% subset, seed 0 (decisions D7,
D24). About 3 GPU-h of training on `free-gpu`; with waits for data, AViT's runs take ~35 min of real time.

```bash
sbatch --array=0-8 --time=01:30:00 --export=ALL,MANIFEST=tasks/lr_search.jsonl cluster/slurm/train_a100.sbatch
```

If a task is preempted (exit code 3) or killed by a storage error (exit code 1 with `Errno 70 Communication
error on send` in its log), resubmit only those indices, e.g. `--array=2,3,6,7`; finished tasks exit at once
and partial ones resume. Never include a task that is still queued or running: two copies of one task would
write the same run folder. `sacct -j <jobid> --format=JobID%16,State,ExitCode,Elapsed` shows each task's state.
`select-lr` can run at any time (CPU only, seconds, on the login node); it chooses a model's rate once all
its rates have finished:

```bash
python -m rbbench select-lr --manifest tasks/lr_search.jsonl
```

It prints each run's validation VRMSE (the selection criterion), loss and timing, the pilot timings (GPU seconds per step, share of time
waiting for data, steps and epochs per budget, real hours needed for 4 h), each model's rate, and the
`model_overrides` block for `configs/experiments/main.yaml`. Results are in `outputs/lr_search/`, with a
Markdown table (`lr_search.md`, VRMSE per field) and two figures (validation VRMSE against the rate; training
loss against GPU time per rate). On the Mac, `cluster/pull.sh` then `OUTPUT_ROOT=outputs python -m rbbench
select-lr` gives the same. The rates go into `main.yaml` on the Mac and `tasks/train.jsonl` is regenerated.

## 4. Feasibility on real data **[gate: owner approval of pilot GPU time]**

```bash
sbatch cluster/slurm/profile_a100.sbatch         # batch 1,4,8,16 x fp32/bf16 x 4 models (ConvLSTM only matters for the extension) + upstream comparison
python -m rbbench make-sweep --experiment pilot --fractions 0.1 --seeds 0 --out tasks/pilot.jsonl  # on the Mac
sbatch cluster/slurm/pilot_a100.sbatch           # kill/resume/skip + evaluation per model, short budgets
```

Report to the owner:
* `outputs/pilots/feasibility.csv`: steps/s, peak GB and estimated steps for the first (1 h) and final (4 h)
  budget (`est_steps_first`, `est_steps_final`);
* the pilot logs;
* resume and skip behaviour.

Then freeze batch size, learning rate and precision (decisions D6–D8) and record them in `docs/decisions.md`.

## 5. Main sweep **[gate: explicit owner approval; 12 core jobs, 4 h of GPU time each, ~4–7 h real]**

First put the search's rates into `configs/experiments/main.yaml` (step 4a). `make-sweep` still defaults to
the earlier grid (`docs/abstract_alignment.md` F2), so pass the core grid explicitly:

```bash
# on the Mac, then commit and push:
python -m rbbench make-sweep --experiment main --models cnext_unet tfno avit \
    --fractions 0.1 1.0 --seeds 0 1 --out tasks/train.jsonl              # 12 rows
mkdir -p logs && sbatch --array=0-11%1 cluster/slurm/train_a100.sbatch   # class account, A100 (script default)
```

Extensions (a third seed, 30% data, ConvLSTM) are separate manifests and need their own approval.

* Watch it with `squeue -u $USER`, `sacct -j <id> --format=JobID,State,Elapsed,MaxRSS` and `seff <id>`. Do
  not poll the queue in a loop.
* Exit code 3 means the job was preempted or hit its time limit with state saved. Resubmit the same array:
  finished tasks skip and the rest resume.
* The paid `gpu` partition requires `sbatch -p gpu -A <account> …` and the owner's permission. It charges
  32 SU per GPU-hour plus 1 SU per core-hour of wall time, waits for `/pub` included: 40 SU/h for
  `train_a100.sbatch` (8 cores), 36 SU/h for `released_a100.sbatch` (4 cores). The owner approved the class
  account `eecs195221_class_gpu` for the 10% runs and the pipeline check (2026-11-09):

  ```bash
  sbatch -p gpu -A eecs195221_class_gpu --array=0,1,4,5,8,9 --time=14:00:00 cluster/slurm/train_a100.sbatch
  sbatch -p gpu -A eecs195221_class_gpu --time=04:00:00 cluster/slurm/released_a100.sbatch
  ```

## 6. Evaluation and results

```bash
sbatch --array=0-11%2 cluster/slurm/eval_a100.sbatch
sbatch --array=0 --export=ALL,BASELINE=1 cluster/slurm/eval_a100.sbatch   # persistence
# Mac:
HPC3_USER=<UCInetID> bash cluster/pull.sh        # outputs without checkpoints
python -m rbbench aggregate                      # tables/ and figures/
```

The cohort must be frozen first (D15). Generating it under `outputs/` keeps the git tree clean, so it can run
while training tasks are queued: `source cluster/env.sh && python -m rbbench make-cohort --out
outputs/eval_cohort.json` (login node, seconds), then pull it, copy it to `tasks/eval_cohort.json`, commit and
push. On the paid partition (owner, 2026-11-09), evaluate one run first, because `eval-task` had not run on
real data before:

```bash
sbatch -p gpu -A eecs195221_class_gpu --array=0 cluster/slurm/eval_a100.sbatch
sbatch -p gpu -A eecs195221_class_gpu --array=0 --export=ALL,BASELINE=1 cluster/slurm/eval_a100.sbatch
sbatch -p gpu -A eecs195221_class_gpu --array=1,4,5,8,9 cluster/slurm/eval_a100.sbatch   # after row 0 passes
```

The released CNextU-Net through the same evaluation (study rollouts from frames 20, 80, 140 and failure horizons,
for the reference row of the rollout table; the pipeline check scores only one step and the rollout from frame 0).
One checkpoint, about 0.5 GPU-hours; it writes `outputs/baselines/released/cnext_unet/evaluations/`:

```bash
sbatch -p gpu -A eecs195221_class_gpu --array=0 --export=ALL,RELEASED=cnext_unet cluster/slurm/eval_a100.sbatch  # paid
```

Correlation and high-correlation time (D27) are opt-in, not part of the default evaluation (owner, 2026-11-13):
`CORRELATION=1` (CLI `--correlation`) adds `corr_<field>` and `corr_mean` to the rollout tables and
`rollout_corr_mean_at` and `high_correlation_time` to the summaries. To add them to finished evaluations,
re-evaluate with `FORCE=1 CORRELATION=1` (it overwrites the earlier outputs, including the pass's wall time that
`tables/gpu_hours.csv` reads; `sacct` keeps the billed record). For the six 10% runs and persistence, about
4 GPU-hours in all, only if the owner decides to report them:

```bash
sbatch --array=0,1,4,5,8,9%2 --export=ALL,FORCE=1,CORRELATION=1 cluster/slurm/eval_a100.sbatch
sbatch --array=0 --export=ALL,BASELINE=1,CORRELATION=1 cluster/slurm/eval_a100.sbatch   # persistence re-evaluates
```

`eval-task` evaluates every milestone of a run (1 h and 4 h) in one pass, including the paper's protocol
(normalised one-step VRMSE and the rollout from frame 0; D15, D20). The core evaluation is clean only
(`eval.noise_sigmas: [0.0]`). `tables/gpu_hours.csv` sums the measured training attempts and evaluation passes
per run and in total (decisions D22); compare its TOTAL row with `sacct` for the billed time.

Keep the checkpoints on HPC3 until the figures are final. Copy anything irreplaceable to CRSP or the Mac,
because `/pub` is not backed up.

## 7. Numerical-solver baseline (Dedalus; CPU work on a class GPU node; D25, bounded by D29)

```bash
# once: the rb-dedalus env, ending with the solver self-test ("passed": true)
sbatch cluster/slurm/setup_dedalus_cpu.sbatch
# rollouts, bounded design (D29): Ra 1e6/1e8/1e10 at Pr 1, 5 trajectories each (tasks 0-14), starts 80 and 140.
# One job per grid (array index 0-5 = 512x128 384x96 256x64 192x48 128x32 64x16) runs its 15 tasks side by side on
# 8 cores; finished rollouts are skipped, so resubmitting resumes. 512x128 takes ~1 h, the others minutes.
sbatch --array=0-5 cluster/slurm/solver_cpu.sbatch
# score with the models' metrics (well-rb env); rerun after more rollouts finish
sbatch cluster/slurm/solver_score_cpu.sbatch
```

The job's log lists each task as done or FAILED; each task logs to `logs/rb4-solver-<job>_<grid>_t<task>.out`.
Each rollout file records its host, CPU model and how many rollouts ran beside it (`concurrent_rollouts`).
A task log that ends in `MPI_Init_thread ... ucx function returned with failed status` ran on a node with a qedr
RoCE card (free nodes hpc3-14-*, hpc3-15-*, 2026-11-21). `solver_cpu.sbatch` sets `UCX_TLS=self,sm,tcp`
against it.

The first rollouts (2026-11-21, arrays 59907918-23) ran on the free partition, one task per array index
(`--array=0-14 --export=ALL,RES=<grid>`), before the owner's partition rule.

On the Mac: `cluster/pull.sh` brings the scored tables (`outputs/baselines/solver_<res>/`); the raw rollouts
(`outputs/solver/`, ~2.5 GB at 512 x 128 and nearly copies of the test data) stay on HPC3. Then
`scripts/findings.py` draws `solver_vs_models_rollout_4h_test` and `solver_cost_accuracy_4h_test`.

## 8. Flow snapshots for the report (class GPU node)

```bash
sbatch cluster/slurm/visualize_cpu.sbatch     # our 10% / 4 h / seed 0 models on two test trajectories, on the GPU
# the 100% / 4 h / seed 0 models on the same trajectories and start (final report; owner, 2026-11-23)
sbatch --export=ALL,VIS_ARGS="--fraction 1.0" cluster/slurm/visualize_cpu.sbatch
# The Well's released CNextU-Net and TFNO on the same trajectories and start (final report appendix; owner, 2026-11-30)
sbatch --export=ALL,VIS_ARGS="--released cnext_unet tfno" cluster/slurm/visualize_cpu.sbatch
```

Writes `outputs/visuals/rollout_<file>__<index>__s<start>__f<fraction>_<label>_s<seed>.npz` (a few frames of the
true flow and each model's rollout, ~5 MB each; `rbbench.visuals`). The fraction is in the name, so the 10% and
100% files sit side by side. The mid-project report's 10% files carry the older name without it; the readers label
every file from its stored metadata.
The released checkpoints go to `outputs/visuals/released_<file>__<index>__s<start>.npz`, loaded as in the pipeline
check (pinned revision and SHA-256; the released TFNO with the forward pass it was trained with); the weights come
from Hugging Face into `$HF_HOME` (`cluster/env.sh`), so the node needs internet on the first run.
After `cluster/pull.sh`, `scripts/findings.py` draws `snapshots_*` and `reports/sync_figures.sh` copies them.

## 9. Dedicated 1 h runs at 10% data (D6, owner 2026-11-11)

`tasks/train_1h.jsonl` (6 rows: CNextU-Net, TFNO, AViT x seeds 0, 1). Each run takes 1 h of GPU training, with the
cosine ending at 1 h.

```bash
sbatch -p gpu -A eecs195221_class_gpu --array=0-5 --time=05:00:00 --export=ALL,MANIFEST=tasks/train_1h.jsonl cluster/slurm/train_a100.sbatch
# after they finish:
sbatch -p gpu -A eecs195221_class_gpu --array=0-5 --time=02:00:00 --export=ALL,MANIFEST=tasks/train_1h.jsonl cluster/slurm/eval_a100.sbatch
```

## 10. Final submission, push 1 (docs/final_plan.md; owner, 2026-11-21)

Nothing else may be pushed while these arrays are queued; push 2 (the uncertainty code, WP9) waits until the
100% training array has left the queue.

```bash
mkdir -p logs
# WP2: the six 100% runs on the paid partition. STAGE_DATA=1 copies the training split (~294 GB) to the node's
# local disk first (A100 nodes: 1.83 TB) and deletes it at the end; if the copy fails, training reads /pub.
# A crash (e.g. a /pub error) restarts the run inside the allocation (cluster/run_with_restarts.sh).
sbatch -p gpu -A eecs195221_class_gpu --array=2,3,6,7,10,11 --time=20:00:00 --tmp=400G \
    --export=ALL,STAGE_DATA=1 cluster/slurm/train_a100.sbatch
# WP4: onset frame per validation and test trajectory (~18 GB read per split; ran on free CPU 2026-11-21)
sbatch cluster/slurm/onset_cpu.sbatch
# WP6: Dedalus env and self-test, then the bounded rollouts (section 7)
sbatch cluster/slurm/setup_dedalus_cpu.sbatch
```

Check the first log of each 100% task: the staging line (GB copied, GB/s; `rbbench_stage.json` in the staged
directory) and the data-wait share in `train_metrics.csv` (the open D23 check for 100%). After the training
and push 2 (never while jobs are queued), WP3:
`sbatch -p gpu -A eecs195221_class_gpu --array=2,3,6,7,10,11 --export=ALL,CORRELATION=1 cluster/slurm/eval_a100.sbatch`
(WP3; correlation is on where it costs nothing, D29).

## 11. Final submission, push 2: uncertainty quantification and noise robustness (D30, D17; WP8, WP9)

Push only after the 100% training array (section 10) has left the queue. Then, on the paid partition:

```bash
# WP3: the 100% evaluation, correlation on (D29)
sbatch -p gpu -A eecs195221_class_gpu --array=2,3,6,7,10,11 --export=ALL,CORRELATION=1 cluster/slurm/eval_a100.sbatch
# UQ-A training: five beta-NLL CNextU-Nets per fraction (tasks/uq.jsonl, 1 h each) and the two MSE 1 h runs at 100%
# (tasks/train_1h_f100.jsonl; the 10% ones exist). The 100% rows copy the data to local disk first.
sbatch -p gpu -A eecs195221_class_gpu --array=0-4 --time=04:00:00 \
    --export=ALL,MANIFEST=tasks/uq.jsonl cluster/slurm/train_a100.sbatch
sbatch -p gpu -A eecs195221_class_gpu --array=5-9 --time=05:00:00 --tmp=400G \
    --export=ALL,MANIFEST=tasks/uq.jsonl,STAGE_DATA=1 cluster/slurm/train_a100.sbatch
sbatch -p gpu -A eecs195221_class_gpu --array=0,1 --time=05:00:00 --tmp=400G \
    --export=ALL,MANIFEST=tasks/train_1h_f100.jsonl,STAGE_DATA=1 cluster/slurm/train_a100.sbatch
# WP8 + WP9 (UQ-B): seed pairs at 4 h and persistence, validation (calibration) and test (noise 0-0.20)
sbatch -p gpu -A eecs195221_class_gpu --array=0-6 cluster/slurm/uq_eval_a100.sbatch
# WP9 (UQ-A), after the UQ runs: the beta-NLL ensembles and their MSE baselines
sbatch -p gpu -A eecs195221_class_gpu --array=7-10 cluster/slurm/uq_eval_a100.sbatch
```

Outputs: `outputs/uq/<ensemble>/{valid,test}/` (`summary.parquet`, `members.parquet`, `cells.npz`, `yprofile.npz`,
`UQ_COMPLETE.json`); pulled by `cluster/pull.sh` with the other outputs. The 100% pairs (indices 1, 3, 5) need the
100% runs to have finished; a task whose runs are not complete stops with "has not finished training" and can be
resubmitted later.

## 12. AViT with its axial attention fixed (owner, 2026-11-24; D32)

The Well's 2-D AViT mixes tokens only along y (`docs/report_notes.md` section 17). `avit_fixed` is the same model
with the attention fixed. Its four runs (`tasks/train_avit_fixed.jsonl`: 10% s0, s1, then 100% s0, s1) use the core
recipe, and all four copy the training split to local disk. On the paid partition, from the repo root:

```bash
mkdir -p logs
T=$(sbatch --parsable -p gpu -A eecs195221_class_gpu --array=0-3 --time=12:00:00 --tmp=400G \
    --export=ALL,MANIFEST=tasks/train_avit_fixed.jsonl,STAGE_DATA=1 cluster/slurm/train_a100.sbatch)
# after training (afterany: a task that did not finish refuses to evaluate and can be resubmitted):
# the test evaluation at 1 h and 4 h, with correlation as the 100% core runs
sbatch -p gpu -A eecs195221_class_gpu --dependency=afterany:$T --array=0-3 \
    --export=ALL,MANIFEST=tasks/train_avit_fixed.jsonl,CORRELATION=1 cluster/slurm/eval_a100.sbatch
# the seed pairs: noise robustness and seed-pair uncertainty (tasks/uq_ensembles.json entries 11, 12)
sbatch -p gpu -A eecs195221_class_gpu --dependency=afterany:$T --array=11,12 cluster/slurm/uq_eval_a100.sbatch
# flow snapshots with all four models (each file is rewritten whole, so pass both manifests)
sbatch --dependency=afterany:$T \
    --export=ALL,VIS_ARGS="--fraction 0.1 --manifest tasks/train.jsonl tasks/train_avit_fixed.jsonl" \
    cluster/slurm/visualize_cpu.sbatch
sbatch --dependency=afterany:$T \
    --export=ALL,VIS_ARGS="--fraction 1.0 --manifest tasks/train.jsonl tasks/train_avit_fixed.jsonl" \
    cluster/slurm/visualize_cpu.sbatch
```

Estimate: ~5–6 h held per training run, ~0.3 h per evaluation, ~0.5 h per seed pair, ~0.2 h per snapshot job:
~26 GPU-hours, ~1,000–1,100 SU. After a submission, check `sacct` for `FAILED 0:53` (launch failures in `/pub`
outages). On the Mac: `rbbench aggregate --tasks tasks/train.jsonl tasks/train_avit_fixed.jsonl`.
