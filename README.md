# Data–Compute Trade-offs in Neural Forecasting of Rayleigh–Bénard Convection

EECS 221 (Machine Learning for Science) final project. We compare three neural-network families, CNextU-Net
(convolutional), TFNO (Fourier neural operator) and AViT (attention), on forecasting Rayleigh–Bénard convection from
The Well. Each model is trained from scratch on 10% or 100% of the training trajectories for one or four hours on one
A100 GPU. The code is the Python package `rbbench`.

* **Report:** `reports/final_acl.pdf` (source `reports/final_acl.tex`)
* **Slides:** `reports/presentation/final_presentation.pdf`

## Data and checkpoints

Neither the dataset nor any trained weights are in this repository.

* **Dataset:** `rayleigh_benard` from The Well (<https://github.com/PolymathicAI/the_well>). It has 1,750
  trajectories (367 GB) with The Well's official train / valid / test split (1,400 / 175 / 175). Download it with
  The Well's tool, which is pinned in our environment, and verify the files:

  ```bash
  export DATA_ROOT=/path/with/400GB/free        # files go to $DATA_ROOT/datasets/rayleigh_benard/
  bash scripts/download_rb.sh train valid test  # runs the-well-download, retries, then verifies every file
  ```

  The Flatiron Institute serves the files at
  `https://sdsc-users.flatironinstitute.org/~polymathic/data/the_well/datasets/rayleigh_benard/`.
* **The Well's released checkpoints:** `polymathic-ai/UNetConvNext-rayleigh_benard` and
  `polymathic-ai/TFNO-rayleigh_benard` on Hugging Face. They serve as references and as the pipeline check, and are
  never used to initialise training. `rbbench` downloads them itself at pinned revisions and checks their SHA-256.
* **Our checkpoints** are not published. Every run can be retrained from the committed task manifests below.
* **Frozen inputs** are committed in `tasks/`: the 10% subset (`subset_10.json`), the test cohort
  (`eval_cohort.json`), each test trajectory's onset frame (`onset_test.json`) and the task manifests.

## Setup

Linux with an 80 GB A100-class GPU (CNextU-Net needs about 61 GB at batch size 64):

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-cuda.txt     # torch 2.8.0 + CUDA 12.8
pip install -r requirements-common.txt   # exact pins, including The Well at commit e63dec8
pip install -e . --no-deps
export DATA_ROOT=/path/to/the_well OUTPUT_ROOT=$PWD/outputs
```

On a Mac without a GPU, install `requirements-mac.txt` instead of `requirements-cuda.txt`. That is enough for the
tests and for rebuilding the tables and figures.

## Running the main experiments

The study has 16 training runs. Each trains for four hours of GPU time and saves checkpoints after one and four
hours. The 12 rows of `tasks/train.jsonl` cover CNextU-Net (rows 0–3), TFNO (4–7) and The Well's AViT as released
(8–11), each at 10% and 100% data with seeds 0 and 1. The 4 rows of `tasks/train_avit_fixed.jsonl` are the corrected
AViT, which the report calls "AViT". The example below runs the corrected AViT on 100% of the data with seed 0
(row 2):

```bash
# once: dataset audit, needed by the physics checks of the evaluation
python -m rbbench inspect-dataset --out outputs/audit/dataset_audit.json

# pipeline check: The Well's released checkpoints scored by our pipeline against the published VRMSE
python -m rbbench eval-released --device cuda

# train one run (resumable), then evaluate its 1 h and 4 h checkpoints on the test cohort
python -m rbbench train-task --manifest tasks/train_avit_fixed.jsonl --task-index 2 --device cuda \
    --resume-if-present --skip-if-complete
python -m rbbench eval-task --manifest tasks/train_avit_fixed.jsonl --task-index 2 --device cuda \
    --cohort tasks/eval_cohort.json --audit outputs/audit/dataset_audit.json

# references: persistence, and the released CNextU-Net through the same evaluation
python -m rbbench eval-baseline --device cuda --cohort tasks/eval_cohort.json --audit outputs/audit/dataset_audit.json
python -m rbbench eval-baseline --released cnext_unet --device cuda \
    --cohort tasks/eval_cohort.json --audit outputs/audit/dataset_audit.json

# robustness to input noise for one model's two seeds (entry 12 of tasks/uq_ensembles.json;
# entries 0-5 and 11 are the other models, entry 6 is persistence)
python -m rbbench eval-uq --index 12 --device cuda
```

**Numerical-solver baseline.** Dedalus runs in its own environment (`environment-dedalus.yml`). Each task restarts
the solver for one of 15 test trajectories (Ra = 1e6, 1e8 and 1e10 at Pr = 1) on one grid (512x128, 384x96, 256x64,
192x48, 128x32 or 64x16):

```bash
conda env create -f environment-dedalus.yml -n rb-dedalus && conda activate rb-dedalus
python scripts/solver_rollouts.py --task-index 0 --resolution 128x32 --design bounded   # tasks 0-14 on each grid
```

Then, back in the main environment, `python -m rbbench eval-solver` scores the rollouts with the models' metrics.

Training refuses to start from a git tree with uncommitted changes, so every run matches a commit (`--allow-dirty`
overrides this).

## Tables, figures and report

Once `outputs/` holds the evaluation results, these steps need neither the data nor a GPU:

```bash
python -m rbbench aggregate --tasks tasks/train.jsonl tasks/train_avit_fixed.jsonl \
    --tables outputs/tables --figures outputs/figures
python scripts/findings.py         # comparison, Nusselt, solver, noise and cost tables in outputs/findings/
python scripts/final_figures.py    # the report's figures in reports/figures/final/
cd reports && pdflatex final_acl && bibtex final_acl && pdflatex final_acl && pdflatex final_acl
```

## As run on UCI HPC3

Our runs used Slurm on UCI HPC3. `cluster/README.md` is the step-by-step runbook, and `cluster/slurm/` holds the job
scripts. The runbook covers the environment, the data download and audit, the pipeline check, the learning-rate
search, the core runs, evaluation, the solver, and the noise and snapshot jobs. `cluster/pull.sh` copies the outputs
back to `outputs/`, without checkpoints or data.

## Tests

```bash
pytest -q
python -m rbbench smoke --device cpu --synthetic --grid 64 32 --steps 3 --all-models
```

The smoke run runs the whole pipeline end to end on tiny models and a small synthetic dataset in the same format.

## Repository layout

```text
src/rbbench/  data loading, models, training, rollouts, evaluation and metrics, noise, onset, solver, aggregation, CLI
configs/      shared settings, model configurations and experiment files
tasks/        frozen manifests: subsets, test cohort, onset frames, training runs
scripts/      dataset download, solver rollouts, tables and figures for the report
cluster/      HPC3 environment, data transfer and Slurm job scripts
tests/        unit and pipeline tests
docs/         every result with its source (report_notes.md), design decisions, plan
reports/      final report and its figures, slides, earlier submissions
```

`AGENTS.md` holds the project's progress log, and `docs/decisions.md` holds the design decisions.
