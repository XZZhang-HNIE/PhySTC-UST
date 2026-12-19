"""Unpaired real target-weather RGB images from ACDC."""

from pathlib import Path

import numpy as np
import torch

from ..models.physical_priors import WEATHER
from .images import read_rgb


class ACDC:
    def __init__(self, root, image_size):
        self.image_size = image_size
        root = Path(root)
        if (root / "rgb_anon").is_dir():
            root = root / "rgb_anon"
        self.paths = {}
        for weather in WEATHER:
            folder = root / weather / "train"
            self.paths[weather] = sorted(folder.rglob("*.png"))
            if not self.paths[weather]:
                raise FileNotFoundError(f"No training PNGs under {folder}")

    def sample(self, weather, count):
        paths = self.paths[weather]
        indices = torch.randint(len(paths), (count,))
        rgb = np.stack([read_rgb(paths[i], self.image_size)[0] for i in indices.tolist()])
        return torch.from_numpy(rgb).permute(0, 3, 1, 2) * 2 - 1
