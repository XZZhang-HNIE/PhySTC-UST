"""Translate nuScenes camera sequences with PhySTC-UST."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from phystc_ust.config import DEFAULT_CONFIG, load_config
from phystc_ust.data import NuScenesSequences
from phystc_ust.models import Generator, PhysicalPriors
from phystc_ust.models.physical_priors import WEATHER


def load_generator(path, device, conditions, config_path=DEFAULT_CONFIG):
    state = torch.load(path, map_location="cpu", weights_only=True)
    previous = state.get("args", {}).get("weather")
    if previous in WEATHER and tuple(conditions) != (previous,):
        raise ValueError(
            f"This checkpoint was trained on {previous} only. Use --weather {previous}."
        )
    config = state.get("config") or load_config(config_path)
    generator = Generator(**config["conv_gru"])
    generator.load_weights(state["G"])
    return generator.to(device).eval(), config


@torch.inference_mode()
def generate(model, source, weather, output, seed):
    device = next(model.parameters()).device
    root = (output / weather).resolve()
    if root == source.root.resolve():
        raise ValueError("Choose a separate output directory to protect source images")
    count = 0
    for index, scene in enumerate(source.scenes, 1):
        # Each batch slot always corresponds to the same camera within this scene.
        state = None
        for token in scene:
            frame, files = source.frame(token, weather, seed)
            fake, state = model(frame["inputs"].to(device), state)
            pixels = ((fake + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu()
            for rgb, (filename, size) in zip(pixels, files):
                path = (root / filename).resolve()
                if not path.is_relative_to(root) or path == (source.root / filename).resolve():
                    raise ValueError(f"Unsafe output path for {filename!r}")
                path.parent.mkdir(parents=True, exist_ok=True)
                image = Image.fromarray(rgb.numpy()).resize(size, Image.Resampling.BICUBIC)
                image.save(path, quality=95)
                count += 1
        print(f"{weather} scene {index}/{len(source.scenes)} | {count} images", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--nuscenes", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("generated"))
    parser.add_argument(
        "--version", choices=["v1.0-trainval", "v1.0-mini"], default="v1.0-trainval"
    )
    parser.add_argument("--split", choices=["train", "val", "all"], default="all")
    parser.add_argument("--weather", choices=[*WEATHER, "all"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    conditions = WEATHER if args.weather == "all" else (args.weather,)
    model, config = load_generator(args.checkpoint, args.device, conditions, args.config)
    source = NuScenesSequences(
        args.nuscenes,
        args.version,
        args.split,
        config["image_size"],
        PhysicalPriors(**config["physical_priors"]),
    )
    for weather in conditions:
        generate(model, source, weather, args.output, args.seed)


if __name__ == "__main__":
    main()
