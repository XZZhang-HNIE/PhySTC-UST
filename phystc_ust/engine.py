"""Joint training for PhySTC-UST."""

from itertools import chain

import torch

from .models import PhySTCUST


class Trainer:
    def __init__(self, config, device):
        self.config = config
        self.device = torch.device(device)
        self.model = PhySTCUST(config).to(self.device)
        training = config["training"]
        adam = dict(lr=training["lr"], betas=tuple(training["betas"]))
        self.opt_G = torch.optim.Adam(
            chain(self.model.generator.parameters(), self.model.ltrp.parameters()), **adam
        )
        self.opt_D = torch.optim.Adam(self.model.discriminator.parameters(), **adam)
        self.bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

    def step(self, batch, weather, real, states=None):
        batch = {key: tensor.to(self.device) for key, tensor in batch.items()}
        self.opt_G.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            translated, losses, carry = self.model(batch, states)

        self.opt_D.zero_grad(set_to_none=True)
        loss_d = self.model.discriminator_loss(real.to(self.device), translated, weather)
        loss_d.backward()
        self.opt_D.step()

        self.model.discriminator.requires_grad_(False)
        try:
            loss_g, loss_adv = self.model.generator_loss(translated, weather, losses)
            loss_g.backward()
            self.opt_G.step()
        finally:
            self.model.discriminator.requires_grad_(True)
        losses.update(L_D=loss_d, L_adv=loss_adv, L_G=loss_g)
        return {key: value.detach() for key, value in losses.items()}, carry

    def train_epoch(self, source, targets, epoch):
        training = self.config["training"]
        seed = training["seed"] + epoch
        torch.manual_seed(seed)
        self.model.train()
        states = None
        windows = source.windows(training["batch_size"], seed)
        for step, (batch, weather, reset) in enumerate(windows, 1):
            real = targets.sample(weather, len(batch["inputs"]))
            losses, states = self.step(batch, weather, real, None if reset else states)
            if step == 1 or step % 50 == 0:
                values = " ".join(f"{key}={value.item():.4f}" for key, value in losses.items())
                print(f"epoch={epoch} step={step} {weather} {values}", flush=True)

    def save(self, path, epoch):
        state = {
            "epoch": epoch,
            "config": self.config,
            "G": self.model.generator.state_dict(),
            "D": self.model.discriminator.state_dict(),
            "nce": self.model.ltrp.patch_nce.state_dict(),
            "opt_G": self.opt_G.state_dict(),
            "opt_D": self.opt_D.state_dict(),
        }
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)

    def resume(self, state):
        self.model.generator.load_weights(state["G"])
        self.model.discriminator.load_state_dict(state["D"])
        self.model.ltrp.patch_nce.load_state_dict(state["nce"])
        self.opt_G.load_state_dict(state["opt_G"])
        self.opt_D.load_state_dict(state["opt_D"])
        return state["epoch"]
