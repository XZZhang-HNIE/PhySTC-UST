"""Weather-conditional discriminator."""

from typing import List

import torch
import torch.nn as nn

from .physical_priors import WEATHER


class ConditionalDiscriminator(nn.Module):
    """Score local image patches for the requested weather condition."""

    def __init__(self):
        super().__init__()
        in_ch, base_ch, n_layers = 3 + len(WEATHER), 64, 3
        self.register_buffer("codes", torch.eye(len(WEATHER)))
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, base_ch, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        ch = base_ch
        for i in range(1, n_layers):
            ch_out = min(ch * 2, 512)
            layers += [
                nn.Conv2d(ch, ch_out, 4, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(ch_out),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            ch = ch_out
        ch_out = min(ch * 2, 512)
        layers += [
            nn.Conv2d(ch, ch_out, 4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(ch_out),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch_out, 1, 4, stride=1, padding=1),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, rgb, weather):
        batch, _, height, width = rgb.shape
        code = self.codes[WEATHER.index(weather)].to(rgb.dtype)
        planes = code[None, :, None, None].expand(batch, -1, height, width)
        return self.net(torch.cat((rgb, planes), dim=1))
