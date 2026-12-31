import json

import numpy as np
import pytest
import reproduce

pytest.importorskip("matplotlib")
from sslseis import explore, pipeline  # noqa: E402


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
