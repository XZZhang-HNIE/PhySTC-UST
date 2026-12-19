<div align="center">
  <h1>PhySTC-UST</h1>
  <h3>Physics-guided Spatio-Temporal Consistency for Unpaired Sequence Translation in Adverse Weather</h3>
  <img src="figs/framework.png" width="100%" alt="PhySTC-UST framework with physical priors, LTRP and ST-Geo">
</div>

## Introduction

PhySTC-UST translates synchronized multi-camera driving sequences into fog, rain, snow and nighttime conditions. A single model learns all four conditions from nuScenes sequences and unpaired ACDC images.

## Getting Started

1. [Environment Setup](docs/setup.md)
2. [Data Preparation](docs/data_preparation.md)
3. [Training and Inference](docs/training_inference.md)

## Model

| Model | Input size | Cameras | Target conditions | Config |
| --- | --- | --- | --- | --- |
| [PhySTC-UST](phystc_ust/models/phystc_ust.py) | 256 × 256 | 6 | Fog, Rain, Snow, Night | [YAML](configs/phystc_ust.yaml) |

- [Physical Priors](phystc_ust/models/physical_priors.py) guide weather translation using source RGB and sparse LiDAR depth.
- [LTRP](phystc_ust/models/ltrp.py) combines local patch matching with recurrent feature propagation for each camera.
- [ST-Geo](phystc_ust/models/st_geo.py) uses depth agreement to weight temporal and cross-view consistency.

## Acknowledgements

We thank the teams behind [nuScenes](https://www.nuscenes.org/), [ACDC](https://acdc.vision.ee.ethz.ch/) and [CUT](https://github.com/taesungp/contrastive-unpaired-translation) for sharing their datasets and code.
