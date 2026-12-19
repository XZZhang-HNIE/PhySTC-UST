"""Joint training of PhySTC-UST on nuScenes and unpaired ACDC images."""

import argparse
from pathlib import Path

import torch

from phystc_ust.config import DEFAULT_CONFIG, load_config
from phystc_ust.data import ACDC, NuScenesSequences
from phystc_ust.engine import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--nuscenes", type=Path, required=True)
    parser.add_argument("--acdc", type=Path, required=True)
    parser.add_argument(
        "--version", choices=["v1.0-trainval", "v1.0-mini"], default="v1.0-trainval"
    )
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    state = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else {}
    config = state.get("config") or load_config(args.config)
    training = config["training"]
    for name in ("epochs", "batch_size", "seed"):
        value = getattr(args, name)
        if value is not None:
            training[name] = value
    if training["epochs"] < 1 or training["batch_size"] < 1:
        parser.error("epochs and batch-size must be positive")

    torch.manual_seed(training["seed"])
    trainer = Trainer(config, args.device)
    start = trainer.resume(state) if state else 0
    del state
    source = NuScenesSequences(
        args.nuscenes, args.version, "train", config["image_size"], trainer.model.physical_priors
    )
    targets = ACDC(args.acdc, config["image_size"])
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(start + 1, training["epochs"] + 1):
        trainer.train_epoch(source, targets, epoch)
        trainer.save(args.output / "latest.pt", epoch)


if __name__ == "__main__":
    main()
