"""Settings shared by joint training and offline generation."""

from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "phystc_ust.yaml"


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config["image_size"] < 32 or config["image_size"] % 4:
        raise ValueError("image_size must be at least 32 and divisible by four")
    if config["conv_gru"]["kernel_size"] % 2 != 1:
        raise ValueError("ConvGRU requires an odd kernel size")
    if config["patch_nce"]["num_patches"] < 1 or config["patch_nce"]["tau_nce"] <= 0:
        raise ValueError("PatchNCE requires positive patch count and temperature")
    geo = config["st_geo"]
    if min(geo["sigma_time"], geo["sigma_view"], geo["tau_vis"]) <= 0:
        raise ValueError("ST-Geo requires positive reliability scales and visibility threshold")
    return config
