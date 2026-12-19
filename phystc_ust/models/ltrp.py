"""Local-Temporal Representation Preservation (LTRP)."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class ConvGRU(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        pad = kernel_size // 2
        combined = in_channels + hidden_channels
        self.conv_z = nn.Conv2d(combined, hidden_channels, kernel_size, padding=pad, bias=False)
        self.conv_r = nn.Conv2d(combined, hidden_channels, kernel_size, padding=pad, bias=False)
        self.conv_n = nn.Conv2d(combined, hidden_channels, kernel_size, padding=pad, bias=False)
        gn_groups = min(32, hidden_channels)
        self.norm_z = nn.GroupNorm(gn_groups, hidden_channels)
        self.norm_r = nn.GroupNorm(gn_groups, hidden_channels)
        self.norm_n = nn.GroupNorm(gn_groups, hidden_channels)

    def forward(self, x: torch.Tensor, h: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, _, H, W = x.shape
        if h is None:
            h = torch.zeros(B, self.hidden_channels, H, W, device=x.device, dtype=x.dtype)
        cat_hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.norm_z(self.conv_z(cat_hx)))
        r = torch.sigmoid(self.norm_r(self.conv_r(cat_hx)))
        cat_rxn = torch.cat([r * h, x], dim=1)
        n = torch.tanh(self.norm_n(self.conv_n(cat_rxn)))
        return (1.0 - z) * h + z * n


class PatchNCE(nn.Module):
    """Match source and translated patches at shared spatial locations."""

    def __init__(self, num_patches, tau_nce):
        super().__init__()
        self.num_patches = num_patches
        self.tau_nce = tau_nce
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 256))
            for dim in (64, 128, 256, 256)
        )

    def forward(self, generator, source, translated):
        # Each call handles a fixed (camera, time). Other sequences provide negatives.
        batch = source.shape[0]
        maps = generator.encoder.rgb_features(torch.cat((translated, source), dim=0))
        losses = []
        for features, head in zip(maps, self.heads):
            features = features.flatten(2).transpose(1, 2)
            idx = torch.randperm(features.shape[1], device=features.device)[: self.num_patches]
            patches = features[:, idx].reshape(2 * batch * len(idx), -1)
            q, k = F.normalize(head(patches).float(), dim=-1).chunk(2)
            logits = (q @ k.T) / self.tau_nce
            labels = torch.arange(len(q), device=q.device)
            losses.append(F.cross_entropy(logits, labels))
        return torch.stack(losses).mean()


class LTRP(nn.Module):
    """Propagate camera-specific ConvGRU states and supervise the RGB branch with PatchNCE."""

    def __init__(self, num_patches, tau_nce):
        super().__init__()
        self.patch_nce = PatchNCE(num_patches, tau_nce)

    def forward(self, generator, inputs, states=None):
        """Propagate each camera state independently across sequence windows."""
        batch, steps, views = inputs.shape[:3]
        outputs, losses, carry = [], [], []
        for camera in range(views):
            state = None if states is None else states[camera][:batch]
            sequence = []
            for t in range(steps):
                x = inputs[:, t, camera]
                # Activation recomputation bounds memory without detaching recurrent updates.
                fake, state = checkpoint(generator, x, state, use_reentrant=False)
                sequence.append(fake)
                losses.append(
                    checkpoint(self.patch_nce, generator, x[:, :3], fake, use_reentrant=False)
                )
                if t == 0:
                    # The next window starts at t+1. Do not advance the overlap twice.
                    carry.append(state.detach())
            outputs.append(torch.stack(sequence, dim=1))
        return torch.stack(outputs, dim=2), torch.stack(losses).mean(), carry
