"""Exercise upstream boundaries without model downloads or third-party checkouts."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dmf_dymeg.baselines import conditional, diffusion, external, llm
from dmf_dymeg.baselines.numeric import finalize_numeric
from dmf_dymeg.pipeline import experiments


@pytest.fixture
def train():
    return pd.DataFrame({"X0": [0., 4., 10., 12.], "X1": [1., 1., 2., 2.], "E": [0, 0, 1, 1]})


def test_external_csv_round_trip_preserves_numbers_and_labels(tmp_path):
    train = pd.DataFrame({"x": [0.30000000000000004, 0.12345678901234566],
                          "code": ["001", "002"], "label": ["NA", "NULL"], "E": [0, 1]})
    echo = ("import json,shutil,sys,pathlib; "
            "job=json.loads(pathlib.Path(sys.argv[1]).read_bytes()); "
            "shutil.copyfile(job['training'],job['synthetic'])")
    worker = external.Runtime((sys.executable, "-c", echo))
    sample = external.generate_external(worker, train, method="echo", mode="pooled", rows_per_env=1,
                                        seed=11, options={}, work=tmp_path, timeout=30)
    pd.testing.assert_frame_equal(train, sample, check_exact=True)


def recipe(method):
    paper = Path(__file__).resolve().parents[1] / "experiments/paper"
    path = "02_generation_benchmark" if method in {"great", "grade", "paft"} else "06_direct_adaptation"
    protocol = experiments.load(paper / path / "cms.yaml")
    return experiments._method_spec(protocol, experiments._cases(protocol)[0], method)


@pytest.mark.parametrize(("method", "limits"), [
    ("great_pooled", [0, 12, 0, 12]), ("great_sep", [0, 4, 10, 12]),
    ("great", [-3, 15, -3, 15]), ("paft", [-3, 15, -3, 15]), ("grade", [-3, 15, -3, 15]),
])
def test_guided_bounds_used_in_next_prompt(method, limits, train, monkeypatch, tmp_path):
    options = recipe(method)
    fits, prefixes, decode_seeds = [], [], []
    sample_seeds, sample = [], llm.sample

    def record_sample(*args, **kwargs):
        sample_seeds.append(kwargs["seed"])
        return sample(*args, **kwargs)

    def fake_fit(name, data, *args, **kwargs):
        fits.append(sorted(data.E.unique().tolist()))
        wrapper = SimpleNamespace(
            model=SimpleNamespace(config=SimpleNamespace(), to=lambda _: None, eval=lambda: None),
            tokenizer=SimpleNamespace(pad_token="pad", pad_token_id=0),
        )
        return llm.Fitted(wrapper, "cpu", ["X0", "X1"], {})

    def fake_numbers(model, tokenizer, device, prompts, *args, **kwargs):
        if "X1 is" in prompts[0]:
            prefixes.extend(float(x.split("X0 is ")[1].split(",")[0]) for x in prompts)
        return [-100.0, 100.0] * (len(prompts) // 2), {}

    monkeypatch.setattr(llm, "fit", fake_fit)
    monkeypatch.setattr(llm, "sample", record_sample)
    monkeypatch.setattr(llm, "batched_generate_numbers", fake_numbers)
    monkeypatch.setattr(llm, "set_seed", decode_seeds.append)
    tables, _ = llm.run(
        options["adapter"], train, 2, options["config"], tmp_path, seed=11,
        checkout=None, fd_checkout=None, mode=options["conditioning"], batches=[],
    )
    assert tables[0].E.tolist() == [0, 0, 1, 1]
    assert tables[0].X0.tolist() == limits == prefixes
    assert fits == ([[0], [1]] if method == "great_sep" else [[0, 1]])
    if method == "great_sep":
        assert decode_seeds == sample_seeds == [10035, 20042]
        assert tables[0].X1.tolist() == [1., 1., 2., 2.]
    elif method == "great_pooled":
        assert decode_seeds == sample_seeds == [10018, 20025]
    else:
        assert sample_seeds == [{"great": 28, "paft": 34, "grade": 42}[method]]


def test_tabddpm_sampling_uses_ema_weights(train, monkeypatch, tmp_path):
    """A single AdamW step updates the scalar by -0.1. Sampling uses 0.1% of that change."""
    torch = pytest.importorskip("torch")
    sampled = []

    class Model(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

    class Diffusion(torch.nn.Module):
        def __init__(self, denoise_fn, **kwargs):
            super().__init__()
            self.model = denoise_fn

        def mixed_loss(self, x, labels):
            return self.model.weight.sum(), torch.zeros(())

        def sample_all(self, rows, batch, weights, ddim):
            sampled.append(self.model.weight.item())
            return torch.zeros(rows, 2), torch.full((rows,), weights.argmax().item())

    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "tab_ddpm.modules", SimpleNamespace(MLPDiffusion=Model))
    monkeypatch.setitem(sys.modules, "tab_ddpm.gaussian_multinomial_diffsuion",
                        SimpleNamespace(GaussianMultinomialDiffusion=Diffusion))
    options = dict(device="cpu", batch_size=4, hidden_layers=[4], diffusion_timesteps=2,
                   learning_rate=0.1, training_steps=1, weight_decay=0)
    table, stats = conditional.tabddpm(train, options, 2, 11, tmp_path)
    assert stats["optimizer_steps"] == 1 and table.E.tolist() == [0, 0, 1, 1]
    assert sampled == pytest.approx([-0.0001, -0.0001], abs=1e-9)


@pytest.mark.parametrize("method", ["tabddpm_env", "radialgan"])
def test_conditioned_adapters_clip_and_preserve_labels(method, train, monkeypatch, tmp_path):
    def upstream(data, options, rows, seed, source):
        pd.testing.assert_frame_equal(data, train)
        assert rows == 2 and seed == 31
        return train.assign(X0=[-1., 13., 1., 8.], X1=99.).iloc[[2, 3, 0, 1]], {}

    monkeypatch.setattr(conditional, "set_seed", lambda _: None)
    monkeypatch.setattr(conditional, "tabddpm" if method == "tabddpm_env" else method, upstream)
    result, _ = conditional.run(method, train, recipe(method)["config"], 2, 31, tmp_path)
    pd.testing.assert_frame_equal(result, train.assign(X0=[0., 12., 1., 8.], X1=2.))
    with pytest.raises(ValueError, match="Nonfinite"):
        finalize_numeric(train.assign(X0=np.inf), train, recipe(method)["config"])


@pytest.mark.parametrize("method", ["tabddpm", "tabsyn", "tabdiff"])
def test_diffusion_conversion_filtering_and_quota(method, train, monkeypatch, tmp_path):
    monkeypatch.setattr(diffusion, "set_seed", lambda _: None)
    monkeypatch.setattr(diffusion, "device_for", lambda _: "cpu")
    monkeypatch.setattr(diffusion, "_scratch", lambda checkout, scratch, method: scratch.mkdir())
    monkeypatch.setattr(sys, "path", sys.path.copy())

    def process(command, check):
        assert "process_dataset.py" in command and check
        info = json.loads(Path("data/Info/paper_case.json").read_text())
        assert (info["num_col_idx"], info["cat_col_idx"], info["target_col_idx"]) == ([0], [2], [1])
        pd.testing.assert_frame_equal(pd.read_csv(info["data_path"]), train)

    def sample(options, device, destination, *args):
        pd.DataFrame({"E": [0.2, 1.1, 5, 1], "X1": [1, 2, 3, 4],
                      "X0": [3, 8, 1, "bad"]}).to_csv(destination, index=False)

    monkeypatch.setattr(diffusion.subprocess, "run", process)
    monkeypatch.setattr(diffusion, "_" + method, sample)
    result, stats = diffusion.run(
        method, tmp_path, train, {}, tmp_path, rows=2, seed=12, regime="cms", case_seed=11,
    )
    assert list(result) == list(train)
    assert result.to_numpy().tolist() == [[3, 1, 0], [3, 1, 0], [8, 2, 1], [8, 2, 1]]
    assert stats["invalid_row_rate"] == .5
