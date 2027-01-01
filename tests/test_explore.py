import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import reproduce

pytest.importorskip("matplotlib")
from sslseis import explore, pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_reconstruction_and_neighbours(tmp_path):
    argv = ["--smoke", "--only", "prepare", "pretrain", "--methods", "mae", "--workdir", str(tmp_path)]
    results = reproduce.main(argv)
    cfg = reproduce.build_cfg(True, tmp_path, None)
    data = pipeline.load_task(cfg, "trigger_class")
    idx = explore.sample_index(data, 30)
    x = np.asarray(data.x[idx[:4]])

    module = explore.load_mae(cfg, "mae", 0, tmp_path / "runs")
    rec, mask = explore.reconstruct(module, x)
    hidden = np.repeat(mask, cfg.encoder.patch_size, axis=1)[:, None].repeat(3, axis=1)
    assert np.array_equal(rec[~hidden], x[~hidden])
    assert not np.allclose(rec[hidden], x[hidden])
    assert explore.load_mae(cfg, "mae-stft", 0, tmp_path / "runs") is None

    encoder = json.loads((results / "encoders.json").read_text())["mae|0"]
    r = explore.hamming_neighbours(cfg, encoder, "trigger_class", int(idx[0]), bits=8, k=5)
    assert len(r["code"]) == 8 and (np.diff(r["distances"]) >= 0).all()
    assert explore.linear_cka(x[:, 0], x[:, 0]) == pytest.approx(1.0)
    for fig in (explore.plot_mae_scheme(x[0]), explore.plot_simclr_scheme(cfg, x[0], x[1])):
        assert fig.axes
    r = explore.code_similarity(cfg, encoder, bits=8, k=5)
    assert r["pairs"].sum() > 0 and (r["same_class"] <= r["pairs"]).all()
    assert explore.plot_similarity(r, n_nearest=3, min_pairs=1).axes
    assert explore.plot_examples({"mae": module}, x[0], x[:2], x[:2], [1.0, 2.0], 100).subfigs


def test_paper_scores():
    probe, codes = (pd.read_csv(ROOT / "scores" / f"{name}.csv") for name in ("probe", "codes"))
    assert (probe["n_seeds"] == 3).all() and (codes["n_seeds"] == 3).all()
    assert len(explore.plot_label_fraction(probe).axes) == len(explore.plot_code_length(codes).axes) == 3
