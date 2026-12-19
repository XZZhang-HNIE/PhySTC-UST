"""Recurrent encoder-decoder for weather translation."""

from typing import List

import torch
import torch.nn as nn

from .ltrp import ConvGRU


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class Encoder(nn.Module):
    """The six-channel generator and RGB PatchNCE branch share all but their stems."""

    def __init__(self):
        super().__init__()
        base_ch, C = 64, 256
        self.enc1 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(6, base_ch, kernel_size=7, bias=False),
            nn.InstanceNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )
        self.enc1_nce = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, base_ch, kernel_size=7, bias=False),
            nn.InstanceNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base_ch * 2, C, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(C),
            nn.ReLU(inplace=True),
        )
        self.btk_front = nn.Sequential(*[ResBlock(C) for _ in range(4)])

    def _encode(self, first):
        second = self.enc2(first)
        third = self.enc3(second)
        return first, second, third, self.btk_front(third)

    def rgb_features(self, rgb):
        """Four RGB feature maps, sharing everything after the first layer."""
        return self._encode(self.enc1_nce(rgb))

    def forward(self, inputs):
        return self._encode(self.enc1(inputs))[-1]


class Decoder(nn.Module):
    """Decode the recurrent state to translated RGB in [-1, 1]."""

    def __init__(self, hidden_channels):
        super().__init__()
        base_ch, C = 64, hidden_channels
        self.btk_back = nn.Sequential(*[ResBlock(C) for _ in range(5)])
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(
                C, base_ch * 2, 3, stride=2, padding=1, output_padding=1, bias=False
            ),
            nn.InstanceNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(
                base_ch * 2, base_ch, 3, stride=2, padding=1, output_padding=1, bias=False
            ),
            nn.InstanceNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )
        self.out_conv = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(base_ch, 3, kernel_size=7),
            nn.Tanh(),
        )

    def forward(self, state):
        return self.out_conv(self.dec2(self.dec1(self.btk_back(state))))


class Generator(nn.Module):
    """One shared recurrent generator for every camera and weather condition."""

    def __init__(self, hidden_channels, kernel_size):
        super().__init__()
        self.encoder = Encoder()
        self.conv_gru = ConvGRU(256, hidden_channels, kernel_size)
        self.decoder = Decoder(hidden_channels)

    def forward(self, inputs, state=None):
        features = self.encoder(inputs)
        state = self.conv_gru(features, state)
        return self.decoder(state), state

    def load_weights(self, weights):
        """Load generator parameters with flat or nested layer names."""
        if "enc1.1.weight" in weights:

            def qualify(name):
                if name.startswith(("enc", "btk_front.")):
                    return "encoder." + name
                if name.startswith(("dec", "out_conv.", "btk_back.")):
                    return "decoder." + name
                return name

            weights = {qualify(key): value for key, value in weights.items()}
        self.load_state_dict(weights)
