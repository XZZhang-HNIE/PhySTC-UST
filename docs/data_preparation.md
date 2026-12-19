# Data Preparation

## nuScenes

Download [nuScenes](https://www.nuscenes.org/download) for the source sequences. Use v1.0-trainval for training or v1.0-mini for a smaller run. Keep the metadata, maps, six camera streams and top LiDAR keyframes under the same root.

```text
nuscenes/
├── maps/
├── v1.0-trainval/
└── samples/
    ├── CAM_FRONT/
    ├── CAM_FRONT_LEFT/
    ├── CAM_FRONT_RIGHT/
    ├── CAM_BACK/
    ├── CAM_BACK_LEFT/
    ├── CAM_BACK_RIGHT/
    └── LIDAR_TOP/
```

Pass the directory containing `samples/` to `--nuscenes`. For the mini release, use the `v1.0-mini/` metadata directory and add `--version v1.0-mini` to both training and inference commands.

## ACDC

Download the [ACDC](https://acdc.vision.ee.ethz.ch/) training images for all four conditions. The loader searches each training directory recursively for PNG files.

```text
ACDC/
└── rgb_anon/
    ├── fog/train/
    ├── rain/train/
    ├── snow/train/
    └── night/train/
```

Pass either `ACDC/` or `ACDC/rgb_anon/` to `--acdc`. Training samples target images independently of nuScenes. Inference only needs nuScenes and a trained checkpoint.

Next · [Training and Inference](training_inference.md)
