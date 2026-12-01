"""Scaling-law helpers (rbbench.scaling): effective data, the floor fit, contrasts and gaps."""
import math

import numpy as np
import pandas as pd
import pytest

from rbbench.scaling import (admissible, configurations, contrasts, effective_data, fit_floor, gaps, profile)


def test_effective_data_first_pass_is_unchanged():
    assert np.allclose(effective_data([10, 100, 1000], 1000), [10, 100, 1000])


def test_effective_data_saturates_at_u_times_one_plus_r_star():
    d = effective_data(1e9, 1000, r_star=15.4)
    assert d == pytest.approx(1000 * (1 + 15.4), rel=1e-6)


def test_effective_data_matches_formula_and_infinite_r_star():
    u, d, r = 27440.0, 775808.0, 15.4
    reps = d / u - 1
    assert effective_data(d, u, r) == pytest.approx(u + u * r * (1 - math.exp(-reps / r)))
    assert effective_data(d, u, math.inf) == pytest.approx(d)
    # each extra pass is worth less than the one before
    passes = effective_data(np.arange(1, 50) * u, u, r)
    assert np.all(np.diff(np.diff(passes)) < 0)


def test_effective_data_rejects_bad_input():
    with pytest.raises(ValueError):
        effective_data(10, 0)
    with pytest.raises(ValueError):
        effective_data(10, 5, r_star=0)


def test_fit_floor_recovers_known_parameters():
    x = np.geomspace(1e4, 1e7, 8)
    y = 0.002 + 3.0 * x ** -0.6
    f = fit_floor(x, y)
    assert f.e_m == pytest.approx(0.002, rel=1e-3)
    assert f.beta == pytest.approx(0.6, rel=1e-3)
    assert f.rms_log < 1e-6
    assert np.allclose(f.predict(x), y, rtol=1e-5)


def test_fit_floor_keeps_the_floor_below_every_loss():
    x = np.array([1e5, 3e5, 1e6])
    y = np.array([0.02, 0.01, 0.012])  # not monotone: the floor still may not exceed the smallest loss
    assert fit_floor(x, y).e_m <= y.min() + 1e-12


def test_fit_floor_needs_three_points():
    with pytest.raises(ValueError):
        fit_floor([1, 2], [1, 2])


def _endpoints():
    rows = []
    for seed in (0, 1):
        for frac, unique in ((0.1, 1000), (1.0, 10000)):
            for budget, samples in (("1h", 4000), ("4h", 16000)):
                d_eff = effective_data(samples, unique, 15.4)
                rows.append(dict(model="m", fraction=frac, budget=budget, seed=seed, samples=samples, unique=unique,
                                 val_loss=float(0.001 + 2.0 * d_eff ** -0.7) * (1 + 0.001 * seed),
                                 train_loss=0.001, val_windows=64))
    return pd.DataFrame(rows)


def test_configurations_average_seeds():
    cfg = configurations(_endpoints())
    assert len(cfg) == 4 and set(cfg.seeds) == {2}


def test_profile_prefers_the_true_r_star():
    cfg = configurations(_endpoints())
    prof = profile(cfg, reference_loss=float(cfg.val_loss.min()), grid=(2.0, 15.4, math.inf))
    best = prof.loc[prof.rms_log.idxmin()]
    assert best.r_star == 15.4
    assert len(admissible(prof, tol=0.01)) >= 1


def test_contrasts_and_gaps():
    cfg = configurations(_endpoints())
    c = contrasts(cfg)
    data = c[c.kind == "data"]
    assert len(data) == 2 and np.allclose(data.unique_ratio, 10) and np.all(data.change < 0)
    comp = c[c.kind == "compute"]
    assert len(comp) == 2 and np.allclose(comp.samples_ratio, 4) and np.all(comp.change < 0)
    g = gaps(cfg)
    assert np.allclose(g.val_over_train, g.val_loss / g.train_loss)
    assert np.allclose(g.passes, g.samples / g.unique)
