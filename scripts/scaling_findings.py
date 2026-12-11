#!/usr/bin/env python
"""Is the error capped by data, by model size, or by training time? A scaling-law reading (Lecture 18; no GPU time).

Reads the training logs of every run whose learning-rate schedule finished, so that each endpoint is annealed:

* the 12 core runs and the corrected AViT's four runs at 4 h (tasks/train.jsonl, tasks/train_avit_fixed.jsonl);
* the dedicated 1 h runs at 10% (tasks/train_1h.jsonl) and CNextU-Net's 1 h runs at 100% (tasks/train_1h_f100.jsonl);
* the learning-rate search's 20-min runs at the chosen rate, 1e-3 (tasks/lr_search.jsonl; seed 0 only, scored on
  512 validation windows instead of 64).

The loss is the validation loss logged at the end of each run (normalised MSE, the training objective; validation,
not test, so nothing here is tuned on the test set). Training loss is the mean of the batch losses logged over the
last 10% of the budget, where the learning rate is below 3% of its peak. The UQ ensembles (beta-NLL loss) are left out.

Writes outputs/findings/scaling/: endpoints.csv (per run), configurations.csv (seed means), contrasts.csv (fit-free:
10x data at equal compute, more compute at equal data), gaps.csv (validation over training loss), profile.csv (the
floor fit L = E_m + B / D'^beta for each R* of Muennighoff's effective data), floor.csv (summary per model), and
solver_floor.csv (the irreducible part E, from the Dedalus restarts at the data's own grid).

    .venv/bin/python scripts/scaling_findings.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from rbbench.scaling import (R_STAR_GRID, admissible, configurations, contrasts, effective_data,  # noqa: E402
                             fit_floor, gaps, profile)

MANIFESTS = ("train", "train_avit_fixed", "train_1h", "train_1h_f100", "lr_search")
SEARCH_LR = "optim.lr=0.001"  # the rate every model uses (D7)
FIT_MODELS = ("cnext_unet", "tfno", "avit")  # avit_fixed has only two annealed endpoints
TRAIN_TAIL = 0.9  # training loss: mean over the last 10% of the budget
# A fit "matches" the points when its rms log residual is within the run-to-run noise: two seeds of one
# configuration differ by up to ~3% in validation loss, and the 20-min points use a different validation sample.
TOLERANCE = 0.03
# The released CNextU-Net (same size and data, trained ~12 h on an H100) against ours at 100% / 4 h, developed
# one-step test VRMSE (docs/report_notes.md section 11). Squared, it bounds the floor in loss (MSE) units.
RELEASED_DEVELOPED, OURS_DEVELOPED = 0.0382, 0.0489


def run_endpoint(run_id: str) -> dict | None:
    folder = REPO / "outputs" / "runs" / run_id
    metrics, prov = folder / "train_metrics.csv", folder / "provenance.json"
    if not metrics.exists() or not prov.exists():
        return None
    m = pd.read_csv(metrics)
    ms = m[m.event.astype(str).str.startswith("milestone_")]
    if ms.empty:
        return None
    last = ms.iloc[-1]
    budget = float(last.train_seconds)
    tail = m[(m.event == "train") & (m.train_seconds >= TRAIN_TAIL * budget) & (m.train_seconds <= budget + 1)]
    p = json.loads(prov.read_text())
    return dict(budget=str(last.event).removeprefix("milestone_"), train_seconds=budget,
                samples=float(last.samples_seen), unique=int(p["n_train_windows"]), n_parameters=int(p["n_parameters"]),
                val_loss=float(last.val_loss), val_vrmse=float(last.val_vrmse), train_loss=float(tail.loss.mean()),
                train_batches=len(tail), val_windows=int(p["n_val_windows"]))


def endpoints() -> pd.DataFrame:
    rows = []
    for manifest in MANIFESTS:
        path = REPO / "tasks" / f"{manifest}.jsonl"
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if manifest == "lr_search" and r.get("overrides") != [SEARCH_LR]:
                continue
            e = run_endpoint(r["run_id"])
            if e is not None:
                rows.append(dict(manifest=manifest, model=r["model"], fraction=float(r["fraction"]), seed=r["seed"],
                                 run_id=r["run_id"], **e))
    d = pd.DataFrame(rows)
    d["passes"] = d.samples / d.unique
    return d


def checkpoint_contrasts() -> pd.DataFrame:
    """1 h -> 4 h inside each 4 h run (the 1 h checkpoint is not annealed). Indicative only; the corrected AViT has
    no dedicated 1 h run, so this is its only compute contrast. In validation loss the 1 h checkpoints are not worse
    than the dedicated (annealed) 1 h runs (CNextU-Net 0.0071 vs 0.0081 at 10%), so these understate the gain."""
    rows = []
    for manifest in ("train", "train_avit_fixed"):
        for line in (REPO / "tasks" / f"{manifest}.jsonl").read_text().splitlines():
            r = json.loads(line)
            p = REPO / "outputs" / "runs" / r["run_id"] / "train_metrics.csv"
            if not p.exists():
                continue
            m = pd.read_csv(p)
            v = m[m.event.isin(["milestone_1h", "milestone_4h"])].set_index("event").val_loss
            if {"milestone_1h", "milestone_4h"} <= set(v.index):
                rows.append(dict(model=r["model"], fraction=float(r["fraction"]), seed=r["seed"],
                                 loss_1h_checkpoint=v["milestone_1h"], loss_4h=v["milestone_4h"]))
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    g = d.groupby(["model", "fraction"], as_index=False)[["loss_1h_checkpoint", "loss_4h"]].mean()
    g["change"] = g.loss_4h / g.loss_1h_checkpoint - 1
    return g


def checkpoint_points(pairs: tuple[tuple[str, float], ...] = (("avit_fixed", 0.1), ("avit_fixed", 1.0),
                                                           ("tfno", 1.0))) -> pd.DataFrame:
    """The 1 h checkpoint of each 4 h run as a point for fig_scaling, for (model, fraction) pairs without a dedicated
    1 h run (the corrected AViT at both fractions, TFNO at 100%; owner, 2026-12-06): samples and validation loss at the 1 h milestone, and the training loss over the last 10% of
    that hour (learning rate still ~85% of its peak, so not annealed). Seed means per model and fraction."""
    rows = []
    for manifest in ("train", "train_avit_fixed"):
        for line in (REPO / "tasks" / f"{manifest}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if (r["model"], float(r["fraction"])) not in pairs:
                continue
            p = REPO / "outputs" / "runs" / r["run_id"] / "train_metrics.csv"
            if not p.exists():
                continue
            m = pd.read_csv(p)
            ms = m[m.event == "milestone_1h"]
            if ms.empty:
                continue
            last = ms.iloc[-1]
            budget = float(last.train_seconds)
            tail = m[(m.event == "train") & (m.train_seconds >= TRAIN_TAIL * budget) & (m.train_seconds <= budget + 1)]
            rows.append(dict(model=r["model"], fraction=float(r["fraction"]), seed=r["seed"], budget="1h_checkpoint",
                             samples=float(last.samples_seen), val_loss=float(last.val_loss),
                             train_loss=float(tail.loss.mean()), train_batches=len(tail)))
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    return (d.groupby(["model", "fraction", "budget"], as_index=False)
            .agg(samples=("samples", "mean"), val_loss=("val_loss", "mean"), train_loss=("train_loss", "mean"),
                 seeds=("seed", "count")))


def solver_floor(outputs: Path) -> pd.DataFrame:
    """Step-1 VRMSE of the Dedalus restart on the data's own grid against our best CNextU-Net (100% / 4 h)."""
    p = outputs / "findings" / "solver_comparison.csv"
    if not p.exists():
        return pd.DataFrame()
    c = pd.read_csv(p)
    solver = c[(c.kind == "solver") & (c.grid == "512x128")].set_index("rayleigh").vrmse_step1
    model = c[(c.model == "cnext_unet") & (c.fraction == 1.0)].groupby("rayleigh").vrmse_step1.mean()
    out = pd.DataFrame({"solver_vrmse_step1": solver, "cnext_unet_100_4h_vrmse_step1": model}).dropna()
    out["ratio"] = out.solver_vrmse_step1 / out.cnext_unet_100_4h_vrmse_step1
    out["ratio_squared"] = out.ratio ** 2  # the share of the loss (MSE) an error of this size would make up
    out["note"] = np.where(out.index >= 1e10, "solver time step too large at Ra 1e10 (D25): not a floor estimate", "")
    return out.reset_index()


def floor_summary(cfg: pd.DataFrame, profiles: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for model, prof in profiles.items():
        ref = cfg[(cfg.model == model) & (cfg.fraction == 1.0) & (cfg.budget == "4h")].val_loss.iloc[0]
        ok = admissible(prof, TOLERANCE)
        best = prof.loc[prof.rms_log.idxmin()]
        rows.append(dict(
            model=model, points=int((cfg.model == model).sum()), loss_100_4h=ref,
            best_r_star=best.r_star, best_e_m=best.e_m, best_beta=best.beta, best_rms_log=best.rms_log,
            admissible_r_star=", ".join("inf" if math.isinf(r) else f"{r:g}" for r in ok.r_star),
            e_m_share_min=ok.e_m_share.min() if len(ok) else np.nan,
            e_m_share_max=ok.e_m_share.max() if len(ok) else np.nan,
            beta_min=ok.beta.min() if len(ok) else np.nan, beta_max=ok.beta.max() if len(ok) else np.nan))
    return pd.DataFrame(rows)


def counterfactuals(cfg: pd.DataFrame, profiles: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """What the best-fitting law predicts from the 100% / 4 h run: repeated windows worth as much as new ones (the
    data limit removed at equal compute), 4x the training samples (16 h), and the floor E_m."""
    rows = []
    for model, prof in profiles.items():
        best = prof.loc[prof.rms_log.idxmin()]
        r = cfg[(cfg.model == model) & (cfg.fraction == 1.0) & (cfg.budget == "4h")].iloc[0]
        law = lambda d: best.e_m + best.b * d ** (-best.beta)  # noqa: E731
        now = law(effective_data(r["samples"], r["unique"], best.r_star))
        rows.append(dict(model=model, r_star=best.r_star, fitted_now=float(now), observed_now=r.val_loss,
                         fresh_data_same_compute=float(law(r["samples"])),
                         four_x_compute_same_data=float(law(effective_data(4 * r["samples"], r["unique"], best.r_star))),
                         floor=best.e_m))
    return pd.DataFrame(rows)


def main(outputs: Path | None = None, out: Path | None = None) -> list[str]:
    outputs = outputs or REPO / "outputs"
    out = out or outputs / "findings" / "scaling"
    out.mkdir(parents=True, exist_ok=True)
    ep = endpoints()
    if ep.empty:
        print("scaling: no runs found")
        return []
    cfg = configurations(ep)
    profiles = {}
    for model in FIT_MODELS:
        c = cfg[cfg.model == model]
        ref = c[(c.fraction == 1.0) & (c.budget == "4h")]
        if len(c) >= 3 and len(ref):
            profiles[model] = profile(c, float(ref.val_loss.iloc[0]), R_STAR_GRID).assign(model=model)
    # Sensitivity: the same fit without the 20-min points (scored on a different validation sample).
    no20 = cfg[cfg.budget != "20m"]
    profiles_no20 = {}
    for model in FIT_MODELS:
        c = no20[no20.model == model]
        ref = c[(c.fraction == 1.0) & (c.budget == "4h")]
        if len(c) >= 3 and len(ref):
            profiles_no20[model] = profile(c, float(ref.val_loss.iloc[0]), R_STAR_GRID).assign(model=model)

    seed_noise = (ep.groupby(["model", "fraction", "budget"]).val_loss
                  .agg(lambda s: np.log(s.max() / s.min()) if len(s) > 1 else np.nan).dropna())
    tables = {
        "endpoints": ep, "configurations": cfg, "contrasts": contrasts(cfg), "gaps": gaps(cfg),
        "checkpoint_contrasts": checkpoint_contrasts(), "checkpoint_points": checkpoint_points(),
        "profile": pd.concat(profiles.values(), ignore_index=True) if profiles else pd.DataFrame(),
        "profile_without_20m": (pd.concat(profiles_no20.values(), ignore_index=True)
                                if profiles_no20 else pd.DataFrame()),
        "floor": floor_summary(cfg, profiles), "floor_without_20m": floor_summary(no20, profiles_no20),
        "counterfactuals": counterfactuals(cfg, profiles), "solver_floor": solver_floor(outputs),
        "released_bound": pd.DataFrame([dict(
            model="cnext_unet", released_developed_vrmse=RELEASED_DEVELOPED, ours_developed_vrmse=OURS_DEVELOPED,
            loss_ratio_bound=(RELEASED_DEVELOPED / OURS_DEVELOPED) ** 2,
            note="same architecture, size and data; trained ~12 h on an H100. Its floor E_m is at most this share of "
                 "our 100%/4 h loss (developed test VRMSE ratio squared; an approximation in loss units)")]),
        "seed_noise": seed_noise.rename("log_max_over_min").reset_index(),
    }
    written = []
    for name, t in tables.items():
        p = out / f"{name}.csv"
        t.to_csv(p, index=False)
        written.append(str(p.relative_to(REPO)))
    pd.set_option("display.width", 200)
    print(tables["floor"].to_string(index=False))
    print(tables["counterfactuals"].to_string(index=False))
    return written


if __name__ == "__main__":
    for w in main():
        print(w)
