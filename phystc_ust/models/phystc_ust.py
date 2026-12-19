"""PhySTC-UST for multi-camera sequence translation."""

import torch
from torch import nn

from .discriminator import ConditionalDiscriminator
from .generator import Generator
from .ltrp import LTRP
from .physical_priors import PhysicalPriors
from .st_geo import STGeo


class PhySTCUST(nn.Module):
    """Physics-guided Spatio-Temporal Consistency for Unpaired Sequence Translation."""

    def __init__(self, config):
        super().__init__()
        self.physical_priors = PhysicalPriors(**config["physical_priors"])
        self.generator = Generator(**config["conv_gru"])
        self.ltrp = LTRP(**config["patch_nce"])
        self.st_geo = STGeo(**config["st_geo"])
        self.discriminator = ConditionalDiscriminator()
        self.lambda_nce = config["training"]["lambda_nce"]

    def forward(self, batch, states=None):
        """Translate a sequence window and compute the LTRP and ST-Geo losses."""
        translated, loss_nce, carry = self.ltrp(self.generator, batch["inputs"], states)
        # Depth discrepancy and reprojection require full precision.
        with torch.autocast(translated.device.type, enabled=False):
            loss_geo, loss_time, loss_view = self.st_geo(
                (translated.float() + 1) / 2, batch["depth"], batch["K"], batch["pose"]
            )
        losses = {
            "L_NCE": loss_nce,
            "L_time": loss_time,
            "L_view": loss_view,
            "L_ST_Geo": loss_geo,
        }
        return translated.flatten(0, 2).float(), losses, carry

    def discriminator_loss(self, real, translated, weather):
        """Train the discriminator on real and detached generated images."""
        pred_real = self.discriminator(real, weather)
        pred_fake = self.discriminator(translated.detach(), weather)
        return 0.5 * ((pred_real - 1).square().mean() + pred_fake.square().mean())

    def generator_loss(self, translated, weather, losses):
        """Combine adversarial, PatchNCE and ST-Geo losses."""
        loss_adv = (self.discriminator(translated, weather) - 1).square().mean()
        loss_g = loss_adv + self.lambda_nce * losses["L_NCE"] + losses["L_ST_Geo"]
        return loss_g, loss_adv
