"""Load Synthcity's RadialGAN core without its unrelated plugin registry."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType


def load(checkout: Path):
    import torch.nn as nn

    source = checkout / "src"
    sys.path.insert(0, str(source))
    import synthcity  # noqa: F401

    package = ModuleType("synthcity.plugins")
    package.__path__ = [str(source / "synthcity/plugins")]
    sys.modules[package.__name__] = package

    def namespace(name: str, members: dict):
        module = ModuleType(f"synthcity.plugins.core.{name}")
        module.__dict__.update(members)
        sys.modules[module.__name__] = module

    # Names referenced solely by the uninstantiated SDK plugin wrapper.
    namespace("plugin", {"Plugin": type("Plugin", (), {})})
    namespace("schema", {"Schema": object})
    namespace("dataloader", {"DataLoader": object})
    names = ("CategoricalDistribution", "Distribution", "FloatDistribution", "IntegerDistribution")
    namespace("distribution", {name: type(name, (), {}) for name in names})

    from synthcity.plugins.core.models import feature_encoder, layers

    activations = {
        "none": nn.Identity, "elu": nn.ELU, "relu": nn.ReLU,
        "leakyrelu": nn.LeakyReLU, "leaky_relu": nn.LeakyReLU,
        "selu": nn.SELU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "softmax": layers.GumbelSoftmax,
        "vanilla_softmax": nn.Softmax,
    }
    encoders = {
        "onehot": feature_encoder.OneHotEncoder, "ordinal": feature_encoder.OrdinalEncoder,
        "label": feature_encoder.LabelEncoder, "standard": feature_encoder.StandardScaler,
        "minmax": feature_encoder.MinMaxScaler, "robust": feature_encoder.RobustScaler,
        "quantile": feature_encoder.GaussianQuantileTransformer,
        "bayesiangmm": feature_encoder.BayesianGMMEncoder,
    }

    def get_nonlin(name, params=None):
        return activations[name.lower().replace("-", "_")](**(params or {}))

    def get_feature_encoder(name, params=None):
        return encoders[name.lower().replace("_", "")](**(params or {}))

    namespace("models.factory", {"get_nonlin": get_nonlin, "get_feature_encoder": get_feature_encoder})
    from synthcity.plugins.domain_adaptation.plugin_radialgan import TabularRadialGAN

    return TabularRadialGAN
