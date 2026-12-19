# Training and Inference

Run the commands from the repository root. Replace the example paths with your local directories.

## Training

Train a single model for fog, rain, snow and night using the [default configuration](../configs/phystc_ust.yaml).

```shell
python train.py --config configs/phystc_ust.yaml --nuscenes ../datasets/nuscenes --acdc ../datasets/ACDC --output ../runs/PhySTC-UST
```

Training uses the nuScenes training split. The default batch contains two scenes. Each epoch updates `latest.pt` in the output directory.

### Resume training

```shell
python train.py --nuscenes ../datasets/nuscenes --acdc ../datasets/ACDC --output ../runs/PhySTC-UST --resume ../runs/PhySTC-UST/latest.pt
```

The checkpoint restores the model, optimizers and configuration. Use `--epochs` to set the total number of epochs, including those already completed.

## Inference

Generate all four conditions for the training and validation scenes.

```shell
python generate.py --nuscenes ../datasets/nuscenes --checkpoint ../runs/PhySTC-UST/latest.pt --weather all --split all --output ../generated
```

To generate only fog on the mini validation split, run

```shell
python generate.py --nuscenes ../datasets/nuscenes --version v1.0-mini --checkpoint ../runs/PhySTC-UST/latest.pt --weather fog --split val --output ../generated
```

| Option | Values | Default |
| --- | --- | --- |
| `--weather` | `fog`, `rain`, `snow`, `night`, `all` | `all` |
| `--split` | `train`, `val`, `all` | `all` |
| `--version` | `v1.0-trainval`, `v1.0-mini` | `v1.0-trainval` |

## Output

Generated keyframes are saved under `<output>/<weather>/samples/<camera>/` with the original filenames and image dimensions. The source annotations remain in the nuScenes directory. Use a different output directory to keep multiple runs.
