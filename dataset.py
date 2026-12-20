"""Shared In-RAM (mmap) multi-resolution aspect-bucketed dataset & DDP sampler."""
import math
import random
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from config import (
    BUCKET_LANDSCAPE,
    BUCKET_PORTRAIT,
    BUCKET_SQUARE,
    LOG_D_MAX,
    LOG_D_MIN,
    LOG_D_RANGE,
    VAL_RES_BY_BUCKET,
)


def _crop_box_matching_ar(h: int, w: int, target_h: int, target_w: int, is_train: bool) -> Tuple[int, int, int, int]:
    """Return (y0, x0, crop_h, crop_w) keeping the maximum area matching target aspect ratio."""
    src_ar = w / float(h)
    tgt_ar = target_w / float(target_h)
    if abs(src_ar - tgt_ar) < 1e-3:
        return 0, 0, h, w
    if src_ar > tgt_ar:
        # Image is wider than target -> crop width
        crop_h = h
        crop_w = max(16, int(round(h * tgt_ar)))
        crop_w = min(crop_w, w)
        max_x = w - crop_w
        x0 = random.randint(0, max_x) if (is_train and max_x > 0) else max_x // 2
        y0 = 0
    else:
        # Image is taller than target -> crop height
        crop_w = w
        crop_h = max(16, int(round(w / tgt_ar)))
        crop_h = min(crop_h, h)
        max_y = h - crop_h
        y0 = random.randint(0, max_y) if (is_train and max_y > 0) else max_y // 2
        x0 = 0
    return y0, x0, crop_h, crop_w


def _apply_color_aug(rgb_u8: np.ndarray) -> np.ndarray:
    """Fast mild photometric augmentation in uint8."""
    # Random brightness/contrast
    if random.random() < 0.8:
        alpha = random.uniform(0.80, 1.20)
        beta = random.uniform(-18.0, 18.0)
        rgb_u8 = np.clip(rgb_u8.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    # Random saturation / hue
    if random.random() < 0.6:
        hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + random.uniform(-6.0, 6.0)) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.80, 1.20), 0, 255)
        rgb_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    # Occasional light Gaussian blur
    if random.random() < 0.15:
        rgb_u8 = cv2.GaussianBlur(rgb_u8, (3, 3), sigmaX=random.uniform(0.3, 1.0))
    return rgb_u8


class InMemoryMoGeDataset(Dataset):
    """Dataset backed by flat binary files via read-only np.memmap.

    When placed in /dev/shm, all DDP processes and DataLoader workers share
    ONE physical RAM copy with zero copy-on-write duplication.
    """

    def __init__(self, cache_dir: str, split: str = "train", is_train: bool = True, res_map: Dict[int, Tuple[int, int]] = None):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.is_train = is_train
        self.res_map = res_map if res_map is not None else VAL_RES_BY_BUCKET

        meta = np.load(self.cache_dir / "meta.npz", allow_pickle=False)
        self.h = meta["h"]
        self.w = meta["w"]
        self.fx = meta["fx"]
        self.fy = meta["fy"]
        self.fov_x = meta["fov_x"]
        self.bucket = meta["bucket"]
        self.rgb_off = meta["rgb_off"]
        self.rgb_len = meta["rgb_len"]
        self.depth_off = meta["depth_off"]
        self.mask_off = meta["mask_off"]
        self.mask_len = meta["mask_len"]
        self.normal_off = meta["normal_off"]

        if split == "train":
            self.indices = meta["train_indices"].astype(np.int64)
        elif split == "val":
            self.indices = meta["val_indices"].astype(np.int64)
        else:
            self.indices = np.arange(len(self.h), dtype=np.int64)

        # Open memmaps lazily per worker process (safe with fork/spawn)
        self._rgb_mm = None
        self._depth_mm = None
        self._mask_mm = None
        self._normal_mm = None

    def _ensure_memmaps(self):
        if self._rgb_mm is None:
            cv2.setNumThreads(0)
            cv2.ocl.setUseOpenCL(False)
            self._rgb_mm = np.memmap(self.cache_dir / "rgb.bin", dtype=np.uint8, mode="r")
            self._depth_mm = np.memmap(self.cache_dir / "depth.bin", dtype=np.uint16, mode="r")
            self._mask_mm = np.memmap(self.cache_dir / "mask.bin", dtype=np.uint8, mode="r")
            self._normal_mm = np.memmap(self.cache_dir / "normal.bin", dtype=np.int8, mode="r")

    def __len__(self) -> int:
        return len(self.indices)

    def _decode_item(self, real_idx: int, target_h: int, target_w: int) -> Dict[str, torch.Tensor]:
        self._ensure_memmaps()
        h = int(self.h[real_idx])
        w = int(self.w[real_idx])
        nh, nw = h // 2, w // 2

        # Slice RGB JPEG bytes & decode
        r0 = int(self.rgb_off[real_idx])
        rl = int(self.rgb_len[real_idx])
        jpg = np.asarray(self._rgb_mm[r0 : r0 + rl])
        bgr = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Slice uint16 log-depth (byte offset -> uint16 element offset)
        d0 = int(self.depth_off[real_idx]) // 2
        d_u16 = np.asarray(self._depth_mm[d0 : d0 + h * w]).reshape(h, w)
        log_d = d_u16.astype(np.float32) * (LOG_D_RANGE / 65535.0) + LOG_D_MIN

        # Slice & unpack mask
        m0 = int(self.mask_off[real_idx])
        ml = int(self.mask_len[real_idx])
        m_packed = np.asarray(self._mask_mm[m0 : m0 + ml])
        mask = np.unpackbits(m_packed)[: h * w].reshape(h, w).astype(np.float32)

        # Slice half-res int8 normal
        n0 = int(self.normal_off[real_idx])
        n_i8 = np.asarray(self._normal_mm[n0 : n0 + nh * nw * 3]).reshape(nh, nw, 3)
        normal = n_i8.astype(np.float32) / 127.0

        fx = float(self.fx[real_idx])
        fy = float(self.fy[real_idx])
        fov_x = float(self.fov_x[real_idx])

        # Aspect-ratio-matching crop (exact metric depth, zero distortion!)
        y0, x0, ch, cw = _crop_box_matching_ar(h, w, target_h, target_w, is_train=self.is_train)
        if ch != h or cw != w:
            rgb = rgb[y0 : y0 + ch, x0 : x0 + cw]
            log_d = log_d[y0 : y0 + ch, x0 : x0 + cw]
            mask = mask[y0 : y0 + ch, x0 : x0 + cw]
            # Adjust normalized intrinsics proportionally for the crop!
            fx = fx * (float(w) / float(cw))
            fy = fy * (float(h) / float(ch))
            fov_x = math.degrees(2.0 * math.atan(0.5 / max(fx, 1e-4)))
            # Crop half-res normal aligned with pixel box
            ny0, nx0 = y0 // 2, x0 // 2
            nch, ncw = max(8, ch // 2), max(8, cw // 2)
            normal = normal[ny0 : ny0 + nch, nx0 : nx0 + ncw]

        # Resize to target (H, W)
        interp_rgb = cv2.INTER_AREA if (target_h < rgb.shape[0]) else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=interp_rgb)
        log_d = cv2.resize(log_d, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        mask = (cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
        normal = cv2.resize(normal, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # Re-normalize normals after resize
        n_norm = np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = np.where(n_norm > 1e-4, normal / np.maximum(n_norm, 1e-4), 0.0).astype(np.float32)

        if self.is_train:
            # Horizontal flip (must negate normal x component!)
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                log_d = np.ascontiguousarray(log_d[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
                normal = np.ascontiguousarray(normal[:, ::-1, :])
                normal[..., 0] = -normal[..., 0]
            rgb = _apply_color_aug(rgb)

        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        log_d_t = torch.from_numpy(np.ascontiguousarray(log_d)).unsqueeze(0).float()
        mask_t = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).float()
        normal_t = torch.from_numpy(np.ascontiguousarray(normal)).permute(2, 0, 1).float()

        return {
            "rgb": rgb_t,
            "log_depth": log_d_t,
            "mask": mask_t,
            "normal": normal_t,
            "fx": torch.tensor(fx, dtype=torch.float32),
            "fy": torch.tensor(fy, dtype=torch.float32),
            "fov_x": torch.tensor(fov_x, dtype=torch.float32),
        }

    def __getitem__(self, item):
        if isinstance(item, tuple):
            real_idx, target_h, target_w = item
            return self._decode_item(int(real_idx), int(target_h), int(target_w))
        real_idx = int(self.indices[item])
        b = int(self.bucket[real_idx])
        th, tw = self.res_map[b]
        return self._decode_item(real_idx, th, tw)


class DistributedAspectBucketBatchSampler(Sampler[List[Tuple[int, int, int]]]):
    """Yields batches of (real_idx, target_h, target_w) with synchronized (H, W) across ALL DDP ranks!"""

    def __init__(
        self,
        dataset: InMemoryMoGeDataset,
        res_pools: Dict[int, List[Tuple[int, int]]],
        batch_size_per_gpu: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.res_pools = res_pools
        self.batch_size = batch_size_per_gpu
        self.global_bs = batch_size_per_gpu * world_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.epoch = 0

        # Partition train real_indices by aspect bucket
        self.bucket_indices = {}
        for b_id in (BUCKET_LANDSCAPE, BUCKET_SQUARE, BUCKET_PORTRAIT):
            mask = dataset.bucket[dataset.indices] == b_id
            arr = dataset.indices[mask].copy()
            if len(arr) > 0:
                self.bucket_indices[b_id] = arr

        # Compute total synchronized global steps per epoch
        self.num_batches = sum(len(v) // self.global_bs for v in self.bucket_indices.values())
        self.num_batches = max(1, self.num_batches)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[Tuple[int, int, int]]]:
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        plan = []  # List of (bucket_id, target_h, target_w, global_slice_indices)

        for b_id, arr in self.bucket_indices.items():
            perm = arr.copy()
            rng.shuffle(perm)
            n_b = len(perm) // self.global_bs
            pool = self.res_pools[b_id]
            for j in range(n_b):
                start = j * self.global_bs
                g_idx = perm[start : start + self.global_bs]
                th, tw = pool[int(rng.integers(0, len(pool)))]
                plan.append((b_id, th, tw, g_idx))

        # Shuffle batch order deterministically (same across all ranks!)
        order = rng.permutation(len(plan))
        for k in order:
            _, th, tw, g_idx = plan[k]
            s = self.rank * self.batch_size
            local_idx = g_idx[s : s + self.batch_size]
            yield [(int(idx), int(th), int(tw)) for idx in local_idx]
