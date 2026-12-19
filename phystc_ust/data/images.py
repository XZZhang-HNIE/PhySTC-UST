"""Common RGB preprocessing for the source and target domains."""

import numpy as np
from PIL import Image


def read_rgb(path, size):
    with Image.open(path) as image:
        resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32) / 255, image.size
