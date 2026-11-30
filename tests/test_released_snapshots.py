"""Snapshots of The Well's released checkpoints (`visualize_rollouts.py --released`): their own file name, kept out of
our runs' snapshot sets, and the appendix figure drawn from them."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from rbbench.visuals import released_snapshot_files, released_snapshot_path, snapshot_files, snapshot_path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
TRAJ = "data/test/rayleigh_benard_Rayleigh_1e8_Prandtl_1.hdf5#0"
STEPS = [1, 3, 6, 12, 20, 30]


def _write(path: Path, models: dict, released: bool, nx: int = 64, ny: int = 16) -> None:
    rng = np.random.default_rng(0)
    truth = rng.random((len(STEPS), nx, ny, 4)).astype(np.float32)
    meta = {"traj_id": TRAJ, "rayleigh": 1e8, "prandtl": 1.0, "start": 80, "steps": STEPS,
            "fields": ["buoyancy", "pressure", "velocity_x", "velocity_y"]}
    if released:
        meta["released"] = {m: {"forward": "test"} for m in models}
    else:
        meta.update({"label": "4h", "fraction": 1.0, "seed": 0, "runs": {m: m for m in models}})
    arrays = {m: truth + 0.1 * (i + 1) * rng.standard_normal(truth.shape).astype(np.float32)
              for i, m in enumerate(models)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, steps=np.array(STEPS), meta=json.dumps(meta), truth=truth, last_input=truth[0],
                        **arrays)


def test_released_file_name_and_kept_out_of_our_snapshot_sets(tmp_path):
    vis = tmp_path / "visuals"
    rel = released_snapshot_path(vis, TRAJ, 80)
    assert rel.name == "released_rayleigh_benard_Rayleigh_1e8_Prandtl_1__0__s080.npz"
    ours = snapshot_path(vis, TRAJ, 80, 1.0, "4h", 0)
    _write(rel, ["cnext_unet", "tfno"], released=True)
    _write(ours, ["cnext_unet", "tfno", "avit_fixed"], released=False)
    assert [p for p, _ in snapshot_files(vis)] == [ours]
    assert released_snapshot_files(vis) == [rel]


def test_released_snapshot_figure(tmp_path):
    import final_figures as F

    _write(released_snapshot_path(tmp_path / "visuals", TRAJ, 80), ["cnext_unet", "tfno"], released=True)
    written = F.released_snapshots(tmp_path, tmp_path / "fig")
    assert sorted(Path(w).name for w in written) == [
        "fig_released_snapshots_rayleigh_benard_Rayleigh_1e8_Prandtl_1__0__s080.pdf",
        "fig_released_snapshots_rayleigh_benard_Rayleigh_1e8_Prandtl_1__0__s080.png"]
    assert F.released_snapshots(tmp_path / "empty", tmp_path / "fig") == []       # no released files: no figure


def test_visualize_script_accepts_only_released_models():
    run = subprocess.run([sys.executable, str(REPO / "scripts" / "visualize_rollouts.py"), "--released", "avit"],
                         capture_output=True, text=True)
    assert run.returncode == 2 and "invalid choice" in run.stderr
