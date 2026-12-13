"""Paper appendix adapters for native label and domain conditioning."""

from __future__ import annotations

import copy
import sys
from itertools import cycle
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from dmf_dymeg.baselines.numeric import finalize_numeric
from dmf_dymeg.dymeg.language_model import set_seed
from dmf_dymeg.pipeline.timing import device_for


def tabddpm(train: pd.DataFrame, options: dict, rows: int, seed: int, checkout: Path):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    sys.path.insert(0, str(checkout))
    from tab_ddpm.gaussian_multinomial_diffsuion import GaussianMultinomialDiffusion
    from tab_ddpm.modules import MLPDiffusion

    device = device_for(options.get("device", "cuda"))
    columns = train.columns.drop("E").tolist()
    x = train[columns].to_numpy(dtype=np.float32)
    y = train["E"].to_numpy(dtype=int)
    n_envs = train["E"].nunique()
    scale = QuantileTransformer(
        n_quantiles=min(1000, len(x)), output_distribution="normal", subsample=None, random_state=seed,
    )
    batches = cycle(DataLoader(
        TensorDataset(torch.from_numpy(scale.fit_transform(x).astype(np.float32)), torch.from_numpy(y).long()),
        batch_size=min(options["batch_size"], len(x)), shuffle=True, num_workers=0,
    ))
    model = MLPDiffusion(
        d_in=len(columns), num_classes=n_envs, is_y_cond=True,
        rtdl_params={"d_layers": options["hidden_layers"], "dropout": options.get("dropout", 0.0)},
        dim_t=options.get("dim_t", 128),
    ).to(device)
    diffusion = GaussianMultinomialDiffusion(
        num_classes=np.array([0]), num_numerical_features=len(columns), denoise_fn=model,
        gaussian_loss_type="mse", num_timesteps=options["diffusion_timesteps"],
        scheduler=options.get("scheduler", "cosine"), device=device,
    ).to(device)
    rate, steps = options["learning_rate"], options["training_steps"]
    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=rate, weight_decay=options.get("weight_decay", 1e-4))
    ema = copy.deepcopy(model).requires_grad_(False)
    diffusion.train()
    for step in range(steps):
        batch_x, batch_y = next(batches)
        optimizer.zero_grad(set_to_none=True)
        multi, gaussian = diffusion.mixed_loss(batch_x.to(device), {"y": batch_y.to(device)})
        (multi + gaussian).backward()
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = rate * (1 - step / steps)
        with torch.no_grad():
            for average, current in zip(ema.parameters(), model.parameters(), strict=True):
                average.mul_(0.999).add_(current, alpha=0.001)
    model.load_state_dict(ema.state_dict())
    diffusion.eval()
    parts = []
    for env in range(n_envs):
        weights = torch.zeros(n_envs, dtype=torch.float32, device=device)
        weights[env] = 1
        values, labels = diffusion.sample_all(
            rows, min(rows, options.get("sampling_batch_size", options["batch_size"])), weights, ddim=False,
        )
        if len(labels) != rows or not (labels == env).all():
            raise RuntimeError(f"TabDDPM-E did not return the requested class label {env}.")
        parts.append(pd.DataFrame(scale.inverse_transform(values.cpu().numpy()), columns=columns).assign(E=env))
    return pd.concat(parts, ignore_index=True), {"optimizer_steps": steps}


def radialgan(train: pd.DataFrame, options: dict, rows: int, seed: int, checkout: Path):
    if checkout is not None:
        from .radial_core import load

        radial_gan = load(checkout)
    else:
        from synthcity.plugins.domain_adaptation.plugin_radialgan import (
            TabularRadialGAN as radial_gan,
        )

    device = device_for(options.get("device", "cuda"))
    hidden, steps = options["hidden_units"], options["n_iter"]
    rate, decay = options["learning_rate"], options.get("weight_decay", 1e-3)
    model = radial_gan(
        train, domain_column="E", n_units_latent=hidden,
        generator_n_layers_hidden=options.get("generator_layers", 2), generator_n_units_hidden=hidden,
        generator_nonlin="relu", generator_n_iter=steps, generator_dropout=0,
        generator_lr=rate, generator_weight_decay=decay, generator_opt_betas=(0.5, 0.999),
        discriminator_n_layers_hidden=options.get("discriminator_layers", 2),
        discriminator_n_units_hidden=hidden, discriminator_nonlin="leaky_relu",
        discriminator_n_iter=1, discriminator_dropout=0.1,
        discriminator_lr=rate, discriminator_weight_decay=decay, discriminator_opt_betas=(0.5, 0.999),
        batch_size=options["batch_size"], n_iter_print=max(100, steps + 1), random_state=seed,
        clipping_value=1, lambda_gradient_penalty=10,
        encoder_max_clusters=options.get("encoder_max_clusters", 10), device=device,
    )
    model.fit(train)
    parts = []
    for env in sorted(train["E"].unique().tolist()):
        table = model.generate(rows, domains=[env])
        if len(table) != rows or not table["E"].eq(env).all():
            raise RuntimeError(f"RadialGAN did not return the requested domain {env}.")
        parts.append(table[train.columns])
    return pd.concat(parts, ignore_index=True), {"training_iterations": steps}


def run(method: str, train: pd.DataFrame, options: dict, rows: int, seed: int, checkout: Path):
    set_seed(seed)
    start = perf_counter()
    adapter = tabddpm if method == "tabddpm_env" else radialgan
    table, stats = adapter(train, options, rows, seed, checkout)
    return finalize_numeric(table, train, options), {**stats, "wall_sec": perf_counter() - start}
