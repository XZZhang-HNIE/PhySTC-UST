"""Synchronized nuScenes keyframes with aligned sparse depth."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.splits import create_splits_scenes
from pyquaternion import Quaternion

from ..models.physical_priors import WEATHER
from .images import read_rgb

CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
)


def transform(record):
    matrix = np.eye(4)
    matrix[:3, :3] = Quaternion(record["rotation"]).rotation_matrix
    matrix[:3, 3] = record["translation"]
    return matrix


def sparse_depth(points, intrinsic, size):
    """Rasterize camera-space XYZ directly at model resolution with a z-buffer."""
    points = points[:, np.isfinite(points).all(0) & (points[2] > 0)]
    uvz = intrinsic @ points
    uv = np.rint(uvz[:2] / uvz[2])
    keep = ((uv >= 0) & (uv < size)).all(0)
    u, v = uv[:, keep].astype(np.int64)
    depth = np.full((size, size), np.inf, np.float32)
    np.minimum.at(depth, (v, u), points[2, keep])
    depth[~np.isfinite(depth)] = 0
    return depth


def stack(items):
    return {k: torch.stack([item[k] for item in items]) for k in items[0]}


class NuScenesSequences:
    """Each scene is an ordered list of synchronized sample tokens."""

    def __init__(self, root, version, split, image_size, physical_priors):
        self.image_size = image_size
        self.physical_priors = physical_priors
        self.root = Path(root)
        self.nusc = NuScenes(version=version, dataroot=str(root), verbose=False)
        prefix = "mini_" if version == "v1.0-mini" else ""
        splits = create_splits_scenes()
        names = set(
            splits[prefix + "train"] + splits[prefix + "val"]
            if split == "all"
            else splits[prefix + split]
        )
        self.scenes = []
        for scene in self.nusc.scene:
            if scene["name"] not in names:
                continue
            tokens = []
            token = scene["first_sample_token"]
            while token:
                tokens.append(token)
                token = self.nusc.get("sample", token)["next"]
            self.scenes.append(tokens)
        if not self.scenes:
            raise ValueError(f"No scenes in {version} / {split}")

    def _sensor(self, token):
        record = self.nusc.get("sample_data", token)
        if not record["is_key_frame"]:
            raise ValueError(f"Expected a keyframe for {token}")
        calibration = self.nusc.get("calibrated_sensor", record["calibrated_sensor_token"])
        ego = self.nusc.get("ego_pose", record["ego_pose_token"])
        return record, calibration, transform(ego) @ transform(calibration)

    def frame(self, token, weather, seed):
        """Read LiDAR once, then account for each sensor's own timestamp and pose."""
        data = self.nusc.get("sample", token)["data"]
        lidar, _, lidar_pose = self._sensor(data["LIDAR_TOP"])
        xyz = LidarPointCloud.from_file(str(self.root / lidar["filename"])).points[:3]
        world = lidar_pose[:3, :3] @ xyz + lidar_pose[:3, 3:]
        views, files = [], []
        for camera in CAMERAS:
            sd, cal, pose = self._sensor(data[camera])
            rgb, (width, height) = read_rgb(self.root / sd["filename"], self.image_size)
            K = (
                np.diag([self.image_size / width, self.image_size / height, 1])
                @ cal["camera_intrinsic"]
            )
            depth = sparse_depth(pose[:3, :3].T @ (world - pose[:3, 3:]), K, self.image_size)
            key = f"{seed}/{sd['token']}/{weather}".encode()
            prior_seed = int.from_bytes(hashlib.blake2s(key, digest_size=4).digest(), "little")
            prior = self.physical_priors(rgb, depth, weather, prior_seed)
            inputs = np.concatenate((rgb, prior), axis=-1) * 2 - 1
            views.append(
                dict(
                    inputs=torch.from_numpy(inputs).permute(2, 0, 1).float(),
                    depth=torch.from_numpy(depth),
                    K=torch.from_numpy(K),
                    pose=torch.from_numpy(pose),
                )
            )
            files.append((sd["filename"], (width, height)))
        return stack(views), files

    def windows(self, batch_size, seed):
        """Slide by one frame. Keep batch slots stable as shorter scenes finish."""
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(self.scenes))
        conditions = []
        for start in range(0, len(order), batch_size):
            group = [self.scenes[i] for i in order[start : start + batch_size]]
            group.sort(key=len, reverse=True)
            if not conditions:
                conditions = list(rng.permutation(WEATHER))
            weather = str(conditions.pop())
            previous = []
            for t in range(len(group[0])):
                current = [
                    self.frame(scene[t], weather, seed)[0] for scene in group if t < len(scene)
                ]
                if t:
                    pairs = [stack([a, b]) for a, b in zip(previous, current)]
                    yield stack(pairs), weather, t == 1
                previous = current
