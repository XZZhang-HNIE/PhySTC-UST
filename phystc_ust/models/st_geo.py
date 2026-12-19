"""Reliability-Weighted Spatio-Temporal Geometry (ST-Geo)."""

import torch
import torch.nn as nn


def _nearest_depth(depth, target, x, y):
    """Find the nearest valid depth around each projected pixel."""
    height, width = depth.shape[-2:]
    offsets = torch.arange(-1, 2, device=x.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    u = x.round().long()[:, None] + dx.flatten()
    v = y.round().long()[:, None] + dy.flatten()
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    samples = depth[target[:, None], v.clamp(0, height - 1), u.clamp(0, width - 1)]
    valid = inside & torch.isfinite(samples) & (samples > 0)
    dist = (u - x[:, None]).square() + (v - y[:, None]).square()
    best = dist.masked_fill(~valid, torch.inf).argmin(dim=1, keepdim=True)
    return samples.masked_fill(~valid, 0).gather(1, best).squeeze(1)


@torch.no_grad()
def _matches(depth, K, pose, source, target, sigma, tau_vis):
    """Map sparse source pixels to target coordinates without a gradient path."""
    height, width = depth.shape[-2:]
    # Compute relative poses before the float32 cast to preserve small baselines.
    transform = torch.linalg.solve(pose[target], pose[source])
    rotation = K[target] @ transform[:, :3, :3] @ torch.linalg.inv(K[source])
    shift = K[target] @ transform[:, :3, 3:]
    projection = torch.cat((rotation, shift), dim=2).float()

    edge, v, u = torch.where(depth[source] > 0)
    d = depth[source[edge], v, u]
    points = torch.stack((u * d, v * d, d, torch.ones_like(d)), dim=1)
    uvz = torch.bmm(projection[edge], points.unsqueeze(-1)).squeeze(-1)
    z = uvz[:, 2]
    x, y = uvz[:, 0] / z, uvz[:, 1] / z
    inside = (z > 0) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    edge, u, v, x, y, z = (item[inside] for item in (edge, u, v, x, y, z))

    measured = _nearest_depth(depth, target[edge], x, y)
    delta = (measured - z).abs() / (z + 1e-6)
    valid = (measured > 0) & (delta <= tau_vis)
    weight = torch.exp(-delta[valid] / sigma)
    return source[edge[valid]], v[valid], u[valid], target[edge[valid]], x[valid], y[valid], weight


def _bilinear(rgb, target, x, y):
    """Sample just the accepted points. Neighbour lookup affects depth only."""
    height, width = rgb.shape[1:3]
    u, v = x.floor().long(), y.floor().long()
    right, bottom = (u + 1).clamp_max(width - 1), (v + 1).clamp_max(height - 1)
    dx, dy = (x - u)[:, None], (y - v)[:, None]
    top_rgb = torch.lerp(rgb[target, v, u], rgb[target, v, right], dx)
    bottom_rgb = torch.lerp(rgb[target, bottom, u], rgb[target, bottom, right], dx)
    return torch.lerp(top_rgb, bottom_rgb, dy)


def _edge_loss(rgb, depth, K, pose, source, target, sigma, tau_vis):
    if not source.numel():
        return rgb.sum() * 0
    a, v, u, b, x, y, weights = _matches(depth, K, pose, source, target, sigma, tau_vis)
    residual = (rgb[a, v, u] - _bilinear(rgb, b, x, y)).abs().sum(dim=-1)
    # One denominator per type across all edges, including the empty-set case.
    return (residual * weights).sum() / (weights.sum() + 1e-6)


class STGeo(nn.Module):
    """Weight temporal and cross-view RGB errors by depth agreement."""

    def __init__(self, sigma_time, sigma_view, tau_vis, lambda_time, lambda_view):
        super().__init__()
        self.sigma_time = sigma_time
        self.sigma_view = sigma_view
        self.tau_vis = tau_vis
        self.lambda_time = lambda_time
        self.lambda_view = lambda_view

    def forward(self, rgb, depth, K, pose):
        """Return L_ST_Geo, L_time and L_view for [B,T,V,3,H,W] generated RGB in [0,1].

        Depth has shape [B,T,V,H,W]. K and camera-to-world pose end in 3x3 and 4x4.
        """
        batch, steps, views = rgb.shape[:3]
        nodes = torch.arange(batch * steps * views, device=rgb.device).view(batch, steps, views)
        images = rgb.flatten(0, 2).permute(0, 2, 3, 1).float()
        data = (
            images,
            depth.flatten(0, 2).float(),
            K.flatten(0, 2).double(),
            pose.flatten(0, 2).double(),
        )
        time = _edge_loss(
            *data, nodes[:, :-1].flatten(), nodes[:, 1:].flatten(), self.sigma_time, self.tau_vis
        )
        # Directed pairs at the same instant only, never across batch elements.
        i, j = torch.where(~torch.eye(views, device=rgb.device, dtype=torch.bool))
        view = _edge_loss(
            *data, nodes[..., i].flatten(), nodes[..., j].flatten(), self.sigma_view, self.tau_vis
        )
        return self.lambda_time * time + self.lambda_view * view, time, view
