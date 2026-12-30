"""Offline routing plots show every effective layer in the checkpoint."""
import argparse
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "eval"))
import routing_matrix as matrix  # noqa: E402


@pytest.mark.parametrize("depth", [4, 28, 108])
def test_plot_reaches_last_layer(tmp_path, monkeypatch, depth):
    pytest.importorskip("matplotlib")
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    def site(i, key):
        return dict(layer=i, sublayer=key, labels=["embedding", f"self:{i}"])

    sites = [site(i, "pre_mlp") for i in range(depth)] + [site(depth, "final")]
    run = tmp_path / "test"
    run.mkdir()
    snapshot = dict(sites=sites, step=15, block_ranges=[[0, 1], [1, depth]], all={"mean": [[.4, .6]] * len(sites)})
    (run / "step_00000015.json").write_text(json.dumps(snapshot))
    key = f"offline/attnres/route/layer_{depth - 1}/pre_mlp/from_self"
    (run / "points.jsonl").write_text(json.dumps({"step": 15, "metrics": {key: .625}}))
    grids = []
    original = Axes.imshow

    def remember(ax, data, *a, **kw):
        grids.append(data)
        return original(ax, data, *a, **kw)

    monkeypatch.setattr(Axes, "imshow", remember)
    monkeypatch.setattr(Figure, "savefig", lambda *a, **kw: None)
    matrix.run_plot(argparse.Namespace(out_dir=str(tmp_path)))
    assert len(grids) == 13
    assert all(g.shape == (depth, 1) for g in grids[1:])
    assert any(g[depth - 1, 0] == .625 for g in grids[1:])
