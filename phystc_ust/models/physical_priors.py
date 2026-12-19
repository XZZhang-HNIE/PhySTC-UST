"""Physical priors for HWC RGB images in [0, 1] and depth in metres."""

from dataclasses import dataclass

import numpy as np

WEATHER = ("fog", "rain", "snow", "night")


def _shift_no_wrap(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    h, w = arr.shape[:2]
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    if src_y1 > src_y0 and src_x1 > src_x0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return out


def _blur_float(mask: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0.0:
        return mask.astype(np.float32)
    out = mask.astype(np.float32)
    iterations = max(1, int(round(radius * 2.0)))
    for _ in range(iterations):
        acc = out.copy()
        weight = 1.0
        for dy, dx, w in (
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, 0.5),
            (-1, 1, 0.5),
            (1, -1, 0.5),
            (1, 1, 0.5),
        ):
            acc += _shift_no_wrap(out, dy, dx) * w
            weight += w
        out = acc / weight
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)


def _directional_streaks(mask: np.ndarray, length: int, angle: float) -> np.ndarray:
    """Stretch sparse impulses into unit-valued line segments without wrap."""
    length = max(1, int(length))
    theta = np.deg2rad(float(angle))
    offsets = []
    for distance in np.linspace(-0.5 * length, 0.5 * length, length + 1):
        offsets.append((int(round(np.sin(theta) * distance)), int(round(np.cos(theta) * distance))))
    streaks = np.zeros_like(mask, dtype=np.float32)
    for dy, dx in dict.fromkeys(offsets):
        streaks = np.maximum(streaks, _shift_no_wrap(mask, dy, dx))
    return streaks


def rain_prior(rgb, distance, gen, rho_rain):
    # Only measured pixels modulate the baseline particle probability.
    probability = rho_rain * (0.10 + 0.20 * distance)
    impulses = (gen.random(distance.shape) < probability).astype(np.float32)
    streaks = _directional_streaks(impulses, length=16, angle=92.0)
    mask = 0.24 * (0.72 * _blur_float(streaks, 0.90) + 0.28 * _blur_float(impulses, 1.8))
    return (
        0.96 * rgb * (1 - mask[..., None])
        + np.array([0.78, 0.84, 0.90], np.float32) * mask[..., None]
    )


def snow_prior(rgb, distance, gen, rho_snow):
    height, width = distance.shape
    r_min, r_max = 1, 3
    center_probability = rho_snow / (np.pi * 2**2)
    centers = gen.random((height, width), dtype=np.float32) < center_probability * (
        0.72 + 0.56 * distance
    )
    random_radius = gen.integers(r_min, r_max + 1, size=(height, width))
    perspective_radius = np.rint(r_max - distance * (r_max - r_min)).astype(np.int32)
    assigned_radius = np.clip(
        np.rint((random_radius + perspective_radius) * 0.5), r_min, r_max
    ).astype(np.int32)

    flakes = np.zeros((height, width), dtype=np.float32)
    for r in range(r_min, r_max + 1):
        group = (centers & (assigned_radius == r)).astype(np.float32)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                radius = np.hypot(dy, dx)
                if radius <= r + 0.20:
                    weight = max(0.28, 1.0 - 0.32 * radius / max(r, 1))
                    flakes = np.maximum(flakes, _shift_no_wrap(group, dy, dx) * weight)
    mask = 0.32 * _blur_float(flakes, 0.70)[..., None]
    base = 0.82 * rgb + 0.08 * _luminance(rgb)[..., None] + 0.08
    return base * (1 - mask) + np.array([0.92, 0.94, 0.96], np.float32) * mask


def fog_prior(rgb, depth, beta_fog, A_fog):
    """Preserve source RGB where LiDAR depth is missing."""
    valid = np.isfinite(depth) & (depth > 0)
    transmission = np.exp(-beta_fog * np.where(valid, depth, 0))[..., None]
    return rgb * transmission + np.asarray(A_fog, dtype=np.float32) * (1 - transmission)


def night_prior(rgb, gen, alpha_n, gamma_n, sigma_n):
    """Apply low-light attenuation and luminance-dependent noise."""
    scale = 0.55 + 0.45 * (1 - _luminance(rgb))
    noise = gen.normal(0, sigma_n, rgb.shape).astype(np.float32)
    return (alpha_n * rgb**gamma_n + scale[..., None] * noise).clip(0, 1)


@dataclass(frozen=True)
class PhysicalPriors:
    """Generate the physical prior for the requested weather condition."""

    beta_fog: float
    A_fog: list[float]
    rho_rain: float
    rho_snow: float
    alpha_n: float
    gamma_n: float
    sigma_n: float

    def __call__(self, rgb, depth, weather, seed):
        if weather == "fog":
            return fog_prior(rgb, depth, self.beta_fog, self.A_fog)
        gen = np.random.default_rng(seed)
        if weather == "night":
            return night_prior(rgb, gen, self.alpha_n, self.gamma_n, self.sigma_n)

        # Use the baseline particle density where depth is missing.
        valid = np.isfinite(depth) & (depth > 0)
        distance = np.full_like(depth, 0.5, dtype=np.float32)
        measured = depth[valid]
        if measured.size and np.ptp(measured) > 0:
            distance[valid] = (measured - measured.min()) / np.ptp(measured)
        if weather == "rain":
            return rain_prior(rgb, distance, gen, self.rho_rain)
        if weather == "snow":
            return snow_prior(rgb, distance, gen, self.rho_snow)
        raise ValueError(f"Unknown weather {weather!r}")
