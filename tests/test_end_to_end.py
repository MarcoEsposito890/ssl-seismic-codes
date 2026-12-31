import json

import pandas as pd
import reproduce

from sslseis.data.features import HANDCRAFTED, RAW
from sslseis.pipeline import SCRATCH

TASKS = {"trigger_class", "distance_trig", "magnitude_trig", "event_noise_trig"}


def test_smoke_chain(tmp_path, capsys):
    argv = ["--smoke", "--workdir", str(tmp_path)]
    results = reproduce.main(argv)
    learned = set(reproduce.METHODS)
    assert set(json.loads((results / "encoders.json").read_text())) == {f"{m}|0" for m in learned}

    probe = pd.read_csv(results / "probe.csv")
    assert set(probe["task"]) == TASKS
    assert set(probe.loc[probe["protocol"] == "linear_probe", "method"]) == learned | {SCRATCH, HANDCRAFTED}
    assert set(probe.loc[probe["protocol"] == "finetune", "method"]) == learned | {SCRATCH}
    assert probe["score"].between(0, 1).all()

    codes = pd.read_csv(results / "codes_all.csv")
    assert set(codes["task"]) == TASKS
    assert set(codes["method"]) == learned | {SCRATCH, HANDCRAFTED, RAW}
    assert set(codes["binarizer"]) == {"float32", "random_sign", "pca_sign", "itq"}
    assert codes["score"].between(0, 1).all()

    # a second call reuses every run
    n_runs = len(list((tmp_path / "runs").rglob("run.json")))
    capsys.readouterr()
    reproduce.main(argv)
    assert len(list((tmp_path / "runs").rglob("run.json"))) == n_runs
    assert "[resume]" in capsys.readouterr().out
