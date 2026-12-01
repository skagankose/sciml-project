"""Scaling-law reading of the training runs (Lecture 18; no GPU time).

Hoffmann et al. (2022) write the loss of a model with N parameters trained on D samples as

    L(N, D) = E + A / N**alpha + B / D**beta.

Our runs differ from that setting in two ways, and this module handles both:

* Budgets are fixed in GPU time, so a 10% and a 100% run process about the same number of samples D; the data
  fraction changes how often each unique window U is repeated. Muennighoff et al. (2023) replace D by the
  effective data D' = U + U R* (1 - exp(-R / R*)), with R = D / U - 1 repetitions (D' = D within the first pass).
* Every model has ~18.6M parameters, so A / N**alpha is a constant for each model. A fit of
  L = E_m + B / D'**beta gives E_m = E + A / N**alpha: the error more data or more training cannot remove at this
  model size. E itself (solver and storage error) is estimated separately, from the numerical solver.

With only three to five annealed endpoints per model the fit is weak, so `profile` scans R* and reports which
values fit within the seed noise; the direct contrasts (`contrasts`) and the train/validation gap (`gaps`) need no
fit at all.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

R_STAR_MUENNIGHOFF = 15.4  # Muennighoff et al. 2023, fitted on language data
R_STAR_GRID = (2.0, 3.0, 5.0, 8.0, 10.0, 15.4, 20.0, 30.0, 50.0, 100.0, 300.0, math.inf)


def effective_data(samples, unique, r_star: float = R_STAR_MUENNIGHOFF) -> np.ndarray:
    """Muennighoff's effective data D' for `samples` processed from `unique` distinct windows.

    D' = D within the first pass; beyond it each repetition is worth less, and D' tends to U (1 + R*) as the
    number of passes grows. r_star = inf means repeated windows count as new ones (D' = D).
    """
    d = np.asarray(samples, dtype=float)
    u = np.broadcast_to(np.asarray(unique, dtype=float), d.shape)
    if np.any(u <= 0) or np.any(d < 0):
        raise ValueError("samples must be >= 0 and unique > 0")
    if math.isinf(r_star):
        return d.copy()
    if r_star <= 0:
        raise ValueError("r_star must be > 0")
    reps = np.maximum(d / u - 1.0, 0.0)
    return np.where(d <= u, d, u + u * r_star * (1.0 - np.exp(-reps / r_star)))


@dataclass(frozen=True)
class FloorFit:
    e_m: float  # E + A / N**alpha: the floor more data and more training cannot remove
    b: float
    beta: float
    rms_log: float  # root-mean-square residual of log L

    def predict(self, d_eff) -> np.ndarray:
        return self.e_m + self.b * np.asarray(d_eff, dtype=float) ** (-self.beta)


def fit_floor(d_eff, loss, beta_max: float = 4.0) -> FloorFit:
    """Fit L = E_m + B / D'**beta by least squares on log L (multiplicative noise), from several starts.

    E_m is kept in [0, min L]: the floor cannot lie above an observed loss.
    """
    x, y = np.asarray(d_eff, dtype=float), np.asarray(loss, dtype=float)
    if x.shape != y.shape or x.size < 3:
        raise ValueError("need at least three (D', L) points of equal length")
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("D' and L must be positive")
    ymin = float(y.min())

    def residual(p):
        e_m, log_b, beta = p
        return np.log(e_m + np.exp(log_b) * x ** (-beta)) - np.log(y)

    best = None
    for beta0 in (0.1, 0.3, 0.6, 1.0, 2.0):
        for share in (0.0, 0.3, 0.6, 0.9, 0.99):
            e0 = share * ymin
            log_b0 = math.log(max(float(y.max()) - e0, 1e-12)) + beta0 * math.log(float(x.min()))
            r = least_squares(residual, [e0, log_b0, beta0], bounds=([0.0, -200.0, 1e-3], [ymin, 200.0, beta_max]))
            if best is None or r.cost < best.cost:
                best = r
    e_m, log_b, beta = best.x
    return FloorFit(float(e_m), float(math.exp(log_b)), float(beta), float(np.sqrt(np.mean(best.fun ** 2))))


def configurations(endpoints: pd.DataFrame) -> pd.DataFrame:
    """Seed means per model, data fraction and budget (one point per configuration, so seeds do not add weight)."""
    g = endpoints.groupby(["model", "fraction", "budget"], as_index=False).agg(
        samples=("samples", "mean"), unique=("unique", "first"), val_loss=("val_loss", "mean"),
        train_loss=("train_loss", "mean"), seeds=("seed", "nunique"), val_windows=("val_windows", "first"))
    return g.sort_values(["model", "fraction", "samples"]).reset_index(drop=True)


def profile(cfg: pd.DataFrame, reference_loss: float, grid=R_STAR_GRID) -> pd.DataFrame:
    """Fit E_m, B, beta for each R* on the grid; E_m is also given as a share of `reference_loss`."""
    rows = []
    for r_star in grid:
        f = fit_floor(effective_data(cfg.samples, cfg.unique, r_star), cfg.val_loss)
        rows.append(dict(r_star=r_star, e_m=f.e_m, b=f.b, beta=f.beta, rms_log=f.rms_log,
                         e_m_share=f.e_m / reference_loss))
    return pd.DataFrame(rows)


def admissible(prof: pd.DataFrame, tol: float) -> pd.DataFrame:
    """Rows of a profile whose fit matches the points within `tol` (rms of log L), e.g. the seed-to-seed spread."""
    return prof[prof.rms_log <= tol]


def relative_change(new: float, old: float) -> float:
    return new / old - 1.0


def contrasts(cfg: pd.DataFrame) -> pd.DataFrame:
    """Direct, fit-free comparisons between configurations of one model.

    data: 10x the unique windows at the same budget (the same samples processed);
    compute: the next longer budget at the same data fraction (more samples processed).
    """
    rows = []
    for model, m in cfg.groupby("model"):
        by = {(r.fraction, r.budget): r for r in m.itertuples()}
        for (frac, budget), r in by.items():
            if frac == 0.1 and (1.0, budget) in by:
                hi = by[(1.0, budget)]
                rows.append(dict(model=model, kind="data", fraction="10% -> 100%", budget=budget,
                                 samples_ratio=hi.samples / r.samples, unique_ratio=hi.unique / r.unique,
                                 loss_from=r.val_loss, loss_to=hi.val_loss,
                                 change=relative_change(hi.val_loss, r.val_loss)))
        for frac, f in m.groupby("fraction"):
            f = f.sort_values("samples")
            for a, b in zip(f.itertuples(), f.iloc[1:].itertuples()):
                rows.append(dict(model=model, kind="compute", fraction=f"{frac:.0%}", budget=f"{a.budget} -> {b.budget}",
                                 samples_ratio=b.samples / a.samples, unique_ratio=1.0,
                                 loss_from=a.val_loss, loss_to=b.val_loss,
                                 change=relative_change(b.val_loss, a.val_loss)))
    return pd.DataFrame(rows)


def gaps(cfg: pd.DataFrame) -> pd.DataFrame:
    """Validation over training loss at each endpoint. Far above 1: the model fits windows it has seen much better
    than new ones (data-limited). Near 1 with a high training loss: it cannot fit even the windows it has seen."""
    out = cfg[["model", "fraction", "budget", "samples", "unique", "train_loss", "val_loss"]].copy()
    out["passes"] = out.samples / out.unique
    out["val_over_train"] = out.val_loss / out.train_loss
    return out
