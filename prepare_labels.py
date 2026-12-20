"""Stage 0: Batched high-VRAM 4-GPU parallel MoGe-2 teacher labeling & flat binary packing.

Groups images by aspect-preserving cache resolution (ch, cw) so MoGe-2 runs in large
batches (~16-20 GB VRAM / GPU on RTX 4090 D) with 8 DataLoader workers/GPU and
overlapping CPU ThreadPool post-processing.
"""
import argparse
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import (
    CACHE_JPEG_QUALITY,
    CACHE_MAX_SIDE,
    CACHE_MIN_SIDE,
    CACHE_NVME,
    D_MAX,
    D_MIN,
    LOG_D_MAX,
    LOG_D_MIN,
    LOG_D_RANGE,
    MAX_GLOBAL_RAM_GB,
    MIN_VALID_RATIO,
    RAW_COCO_NVME,
    SPLIT_SEED,
    TEACHER_NUM_TOKENS,
    TEACHER_WEIGHTS,
    VAL_SIZE,
    ensure_dir,
    get_aspect_bucket,
)
from ram_guard import check_ram_safe, format_ram_status


def compute_cache_hw(orig_h: int, orig_w: int, max_side: int = CACHE_MAX_SIDE, min_side: int = CACHE_MIN_SIDE) -> Tuple[int, int]:
    scale = float(max_side) / float(max(orig_h, orig_w))
    h = int(round(orig_h * scale / 8.0)) * 8
    w = int(round(orig_w * scale / 8.0)) * 8
    h = max(min_side, min(max_side, h))
    w = max(min_side, min(max_side, w))
    return h, w


def compute_teacher_hw(ch: int, cw: int, teacher_max_side: int = 512) -> Tuple[int, int]:
    scale = float(teacher_max_side) / float(max(ch, cw))
    th = max(128, int(round(ch * scale / 14.0)) * 14)
    tw = max(128, int(round(cw * scale / 14.0)) * 14)
    return th, tw


def valid_weighted_log_depth_resize(depth_np: np.ndarray, valid_np: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    log_d = np.log(np.clip(np.where(valid_np, depth_np, D_MIN), D_MIN, D_MAX)).astype(np.float32)
    w_mask = valid_np.astype(np.float32)
    num = cv2.resize(log_d * w_mask, (out_w, out_h), interpolation=cv2.INTER_AREA)
    den = cv2.resize(w_mask, (out_w, out_h), interpolation=cv2.INTER_AREA)
    out = np.where(den > 1e-4, num / np.maximum(den, 1e-4), cv2.resize(log_d, (out_w, out_h), interpolation=cv2.INTER_NEAREST))
    return np.clip(out, LOG_D_MIN, LOG_D_MAX)


def scan_image_shapes(raw_dir: Path, max_images: int = 0) -> List[Tuple[str, int, int, int, int]]:
    """Fast parallel header scan -> list of (filename, orig_h, orig_w, ch, cw)."""
    all_files = sorted([p.name for p in raw_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if max_images > 0:
        all_files = all_files[:max_images]

    def _probe(fname: str):
        p = raw_dir / fname
        try:
            with Image.open(p) as im:
                w, h = im.size
            if h < 32 or w < 32:
                return None
            ch, cw = compute_cache_hw(h, w, max_side=CACHE_MAX_SIDE, min_side=CACHE_MIN_SIDE)
            return (fname, h, w, ch, cw)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=32) as ex:
        results = list(ex.map(_probe, all_files))
    return [r for r in results if r is not None]


class GroupedBatchDataset(Dataset):
    """Each item corresponds to ONE homogeneous-(ch, cw) batch for zero-padding GPU inference."""

    def __init__(self, raw_dir: Path, batches: List[Tuple[int, int, List[Tuple[str, int, int]]]], teacher_max_side: int = 512):
        self.raw_dir = raw_dir
        self.batches = batches
        self.teacher_max_side = teacher_max_side

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int):
        ch, cw, items = self.batches[idx]
        th, tw = compute_teacher_hw(ch, cw, self.teacher_max_side)

        t_imgs = []
        c_bgrs = []
        valid_meta = []
        for fname, oh, ow in items:
            bgr = cv2.imread(str(self.raw_dir / fname), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            # Cache RGB JPEG
            bgr_c = cv2.resize(bgr, (cw, ch), interpolation=cv2.INTER_AREA)
            # Teacher input RGB float32
            if (th, tw) == (ch, cw):
                rgb_t = cv2.cvtColor(bgr_c, cv2.COLOR_BGR2RGB)
            else:
                rgb_t = cv2.cvtColor(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA if th < oh else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            t_imgs.append(torch.from_numpy(rgb_t).permute(2, 0, 1))
            c_bgrs.append(bgr_c)
            valid_meta.append((fname, oh, ow, ch, cw))

        if not t_imgs:
            return None
        # Keep uint8 on CPU -> pinned transfer -> float32/255 on GPU (4x less PCIe bandwidth!)
        img_u8 = torch.stack(t_imgs, dim=0)  # (B, 3, th, tw) uint8
        return img_u8, c_bgrs, valid_meta


def _collate_passthrough(batch):
    return batch[0]


def _encode_one(args):
    meta, bgr_c, depth_np, mask_np, normal_np, fx, fy = args
    fname, orig_h, orig_w, ch, cw = meta
    valid = mask_np & np.isfinite(depth_np) & (depth_np > D_MIN) & (depth_np < D_MAX)
    valid_ratio = float(valid.mean())
    if valid_ratio < MIN_VALID_RATIO:
        return None
    if not (np.isfinite(fx) and np.isfinite(fy) and fx > 0.05 and fy > 0.05):
        return None
    fov_x = float(math.degrees(2.0 * math.atan(0.5 / max(fx, 1e-4))))

    # 1) RGB JPEG bytes
    ok, jpg_buf = cv2.imencode(".jpg", bgr_c, [int(cv2.IMWRITE_JPEG_QUALITY), CACHE_JPEG_QUALITY])
    if not ok:
        return None
    jpg_bytes = jpg_buf.tobytes()

    # 2) Log-depth uint16
    log_d_rs = valid_weighted_log_depth_resize(depth_np, valid, ch, cw)
    u16 = np.round((log_d_rs - LOG_D_MIN) / LOG_D_RANGE * 65535.0).clip(0, 65535).astype(np.uint16)
    depth_bytes = u16.tobytes()

    # 3) Valid mask bit-packed
    mask_rs = cv2.resize(valid.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    mask_bytes = np.packbits(mask_rs.reshape(-1)).tobytes()

    # 4) Surface normal at half-res (ch//2, cw//2, 3) int8
    nh, nw = ch // 2, cw // 2
    nz_mean = None
    if normal_np is not None:
        nz_vals = normal_np[..., 2][valid]
        if nz_vals.size > 0:
            nz_mean = float(np.mean(nz_vals))
        n_np = np.where(np.isfinite(normal_np), normal_np, 0.0).astype(np.float32)
        n_rs = cv2.resize(n_np, (nw, nh), interpolation=cv2.INTER_LINEAR)
        n_norm = np.linalg.norm(n_rs, axis=-1, keepdims=True)
        n_rs = np.where(n_norm > 1e-4, n_rs / np.maximum(n_norm, 1e-4), 0.0)
        n_i8 = np.clip(np.round(n_rs * 127.0), -127, 127).astype(np.int8)
    else:
        n_i8 = np.zeros((nh, nw, 3), dtype=np.int8)
    norm_bytes = n_i8.tobytes()

    return (
        fname, orig_h, orig_w, ch, cw, fx, fy, fov_x, valid_ratio,
        get_aspect_bucket(ch, cw), jpg_bytes, depth_bytes, mask_bytes, norm_bytes, nz_mean
    )


def infer_with_oom_fallback(teacher, img_f32: torch.Tensor, num_tokens: int):
    """Run batched teacher.infer; recursively split batch in half if CUDA OOM occurs."""
    try:
        out = teacher.infer(
            img_f32,
            num_tokens=num_tokens,
            apply_mask=False,
            force_projection=True,
            use_fp16=True,
        )
        depth = out["depth"].float().cpu().numpy()
        mask = out["mask"].bool().cpu().numpy() if "mask" in out else np.ones_like(depth, dtype=bool)
        normal = out["normal"].float().cpu().numpy() if "normal" in out else None
        intr = out["intrinsics"].float().cpu().numpy()
        return depth, mask, normal, intr
    except torch.cuda.OutOfMemoryError:
        b = img_f32.shape[0]
        if b <= 1:
            raise
        torch.cuda.empty_cache()
        mid = b // 2
        print(f"  [OOM FALLBACK] Splitting batch {b} -> {mid} + {b - mid}", flush=True)
        d1, m1, n1, i1 = infer_with_oom_fallback(teacher, img_f32[:mid], num_tokens)
        d2, m2, n2, i2 = infer_with_oom_fallback(teacher, img_f32[mid:], num_tokens)
        depth = np.concatenate([d1, d2], axis=0)
        mask = np.concatenate([m1, m2], axis=0)
        normal = np.concatenate([n1, n2], axis=0) if (n1 is not None and n2 is not None) else None
        intr = np.concatenate([i1, i2], axis=0)
        return depth, mask, normal, intr


def merge_rank_outputs(cache_dir: Path, world_size: int, val_size: int = VAL_SIZE, seed: int = SPLIT_SEED):
    print(f"[MERGE] Merging outputs from {world_size} ranks into {cache_dir} ...", flush=True)
    t0 = time.time()

    final_names = ["rgb.bin", "depth.bin", "mask.bin", "normal.bin"]
    fps = {k: open(cache_dir / k, "wb") for k in final_names}
    offsets = {k: 0 for k in final_names}

    all_records = defaultdict(list)
    total_kept = 0
    for r in range(world_size):
        meta_path = cache_dir / f"rank{r}_meta.npz"
        if not meta_path.exists():
            continue
        meta = np.load(meta_path, allow_pickle=False)
        n = len(meta["filenames"])
        if n == 0:
            continue

        base_off = dict(offsets)
        for k in final_names:
            rfile = cache_dir / f"rank{r}_{k}"
            with open(rfile, "rb") as rf:
                while True:
                    chunk = rf.read(64 * 1024 * 1024)
                    if not chunk:
                        break
                    fps[k].write(chunk)
                    offsets[k] += len(chunk)

        for field in ["filenames", "orig_h", "orig_w", "h", "w", "fx", "fy", "fov_x", "valid_ratio", "bucket", "rgb_len", "mask_len"]:
            all_records[field].append(meta[field])
        all_records["rgb_off"].append(meta["rgb_off"].astype(np.int64) + base_off["rgb.bin"])
        all_records["depth_off"].append(meta["depth_off"].astype(np.int64) + base_off["depth.bin"])
        all_records["mask_off"].append(meta["mask_off"].astype(np.int64) + base_off["mask.bin"])
        all_records["normal_off"].append(meta["normal_off"].astype(np.int64) + base_off["normal.bin"])
        total_kept += n

    for fp in fps.values():
        fp.close()

    merged = {k: np.concatenate(v, axis=0) for k, v in all_records.items()}
    order = np.argsort(merged["filenames"])
    merged = {k: v[order] for k, v in merged.items()}

    rng = np.random.default_rng(seed)
    n_total = len(merged["filenames"])
    actual_val = min(val_size, max(1, n_total // 10)) if n_total < val_size * 2 else val_size
    buckets = merged["bucket"]
    val_list = []
    for b_id in (0, 1, 2):
        b_idx = np.where(buckets == b_id)[0]
        if len(b_idx) == 0:
            continue
        k = min(len(b_idx), max(1, int(round(actual_val * len(b_idx) / float(n_total)))))
        val_list.append(rng.choice(b_idx, size=k, replace=False))
    val_indices = np.sort(np.concatenate(val_list).astype(np.int32))
    is_val = np.zeros(n_total, dtype=bool)
    is_val[val_indices] = True
    train_indices = np.where(~is_val)[0].astype(np.int32)

    merged["train_indices"] = train_indices
    merged["val_indices"] = val_indices
    np.savez(cache_dir / "meta.npz", **merged)

    for r in range(world_size):
        for k in final_names + ["meta.npz"]:
            p = cache_dir / f"rank{r}_{k}"
            if p.exists():
                p.unlink()

    sizes = {k: (cache_dir / k).stat().st_size / (1024 ** 3) for k in final_names}
    total_gb = sum(sizes.values())
    b_counts = {b: int((buckets == b).sum()) for b in (0, 1, 2)}
    print(
        f"[MERGE DONE] {total_kept} images in {time.time() - t0:.1f}s | "
        f"train={len(train_indices)}, val={len(val_indices)} | buckets={b_counts} | "
        f"total={total_gb:.2f} GB ({', '.join(f'{k}={v:.2f}G' for k, v in sizes.items())})",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default=RAW_COCO_NVME)
    parser.add_argument("--out_dir", type=str, default=CACHE_NVME)
    parser.add_argument("--weights", type=str, default=TEACHER_WEIGHTS)
    parser.add_argument("--num_tokens", type=int, default=TEACHER_NUM_TOKENS)
    parser.add_argument("--teacher_max_side", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--val_size", type=int, default=VAL_SIZE)
    parser.add_argument("--max_ram_gb", type=float, default=MAX_GLOBAL_RAM_GB)
    args = parser.parse_args()

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world_size, local_rank = 0, 1, 0

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    out_dir = ensure_dir(args.out_dir)
    raw_dir = Path(args.raw_dir)

    # Scan headers and group by (ch, cw) identically across ranks via deterministic sort
    t_scan = time.time()
    records = scan_image_shapes(raw_dir, max_images=args.max_images)
    groups = defaultdict(list)
    for fname, oh, ow, ch, cw in records:
        groups[(ch, cw)].append((fname, oh, ow))

    all_batches = []
    for (ch, cw) in sorted(groups.keys()):
        items = groups[(ch, cw)]
        for s in range(0, len(items), args.batch_size):
            all_batches.append((ch, cw, items[s : s + args.batch_size]))

    my_batches = all_batches[rank::world_size]
    my_total_imgs = sum(len(b[2]) for b in my_batches)

    if rank == 0:
        print(
            f"[BATCH LABEL] scanned {len(records)} imgs in {time.time()-t_scan:.1f}s -> "
            f"{len(groups)} shape groups, {len(all_batches)} batches (bs={args.batch_size}, "
            f"world={world_size}, workers/gpu={args.num_workers}, teacher_max_side={args.teacher_max_side}) | "
            f"{format_ram_status()}",
            flush=True,
        )

    from moge.model.v2 import MoGeModel

    teacher = MoGeModel.from_pretrained(args.weights).to(device).eval()

    ds = GroupedBatchDataset(raw_dir, my_batches, teacher_max_side=args.teacher_max_side)
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=_collate_passthrough,
        prefetch_factor=4 if args.num_workers > 0 else None,
        persistent_workers=False,
    )

    f_rgb = open(out_dir / f"rank{rank}_rgb.bin", "wb")
    f_depth = open(out_dir / f"rank{rank}_depth.bin", "wb")
    f_mask = open(out_dir / f"rank{rank}_mask.bin", "wb")
    f_norm = open(out_dir / f"rank{rank}_normal.bin", "wb")

    off_rgb = off_depth = off_mask = off_norm = 0
    recs = defaultdict(list)
    seen = kept = skipped = 0
    nz_means = []
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=8) as enc_pool, torch.inference_mode():
        for b_idx, item in enumerate(loader):
            if item is None:
                continue
            img_u8, c_bgrs, valid_meta = item
            img_f32 = img_u8.to(device=device, non_blocking=True).float() / 255.0

            depth_np, mask_np, normal_np, intr_np = infer_with_oom_fallback(teacher, img_f32, args.num_tokens)

            tasks = []
            for j in range(len(valid_meta)):
                n_j = normal_np[j] if normal_np is not None else None
                fx = float(intr_np[j, 0, 0])
                fy = float(intr_np[j, 1, 1])
                tasks.append((valid_meta[j], c_bgrs[j], depth_np[j], mask_np[j], n_j, fx, fy))

            encoded = list(enc_pool.map(_encode_one, tasks))
            for res in encoded:
                seen += 1
                if res is None:
                    skipped += 1
                    continue
                (fname, orig_h, orig_w, ch, cw, fx, fy, fov_x, valid_ratio, bucket,
                 jpg_bytes, depth_bytes, mask_bytes, norm_bytes, nz_mean) = res

                if nz_mean is not None and len(nz_means) < 100:
                    nz_means.append(nz_mean)

                f_rgb.write(jpg_bytes)
                f_depth.write(depth_bytes)
                f_mask.write(mask_bytes)
                f_norm.write(norm_bytes)

                recs["filenames"].append(fname)
                recs["orig_h"].append(orig_h)
                recs["orig_w"].append(orig_w)
                recs["h"].append(ch)
                recs["w"].append(cw)
                recs["fx"].append(fx)
                recs["fy"].append(fy)
                recs["fov_x"].append(fov_x)
                recs["valid_ratio"].append(valid_ratio)
                recs["bucket"].append(bucket)
                recs["rgb_off"].append(off_rgb)
                recs["rgb_len"].append(len(jpg_bytes))
                recs["depth_off"].append(off_depth)
                recs["mask_off"].append(off_mask)
                recs["mask_len"].append(len(mask_bytes))
                recs["normal_off"].append(off_norm)

                off_rgb += len(jpg_bytes)
                off_depth += len(depth_bytes)
                off_mask += len(mask_bytes)
                off_norm += len(norm_bytes)
                kept += 1

            if (b_idx + 1) % 50 == 0 or (b_idx + 1) == len(my_batches):
                elapsed = time.time() - t_start
                ips = seen / max(elapsed, 1e-3)
                eta = (my_total_imgs - seen) / max(ips, 1e-3)
                if rank == 0:
                    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    print(
                        f"[R{rank}] batch {b_idx+1}/{len(my_batches)} ({seen}/{my_total_imgs}, kept={kept}, skip={skipped}) | "
                        f"{ips:.2f} img/s/gpu (~{ips*world_size:.1f} total) | ETA={eta/60:.1f} min | "
                        f"peakVRAM={vram_mb:.0f}MB | {format_ram_status()}",
                        flush=True,
                    )
                check_ram_safe(limit_gb=args.max_ram_gb, context=f"prepare_labels rank{rank} b{b_idx+1}")

    f_rgb.close()
    f_depth.close()
    f_mask.close()
    f_norm.close()

    np.savez(
        out_dir / f"rank{rank}_meta.npz",
        filenames=np.array(recs["filenames"], dtype=str),
        orig_h=np.array(recs["orig_h"], dtype=np.int16),
        orig_w=np.array(recs["orig_w"], dtype=np.int16),
        h=np.array(recs["h"], dtype=np.int16),
        w=np.array(recs["w"], dtype=np.int16),
        fx=np.array(recs["fx"], dtype=np.float32),
        fy=np.array(recs["fy"], dtype=np.float32),
        fov_x=np.array(recs["fov_x"], dtype=np.float32),
        valid_ratio=np.array(recs["valid_ratio"], dtype=np.float32),
        bucket=np.array(recs["bucket"], dtype=np.int8),
        rgb_off=np.array(recs["rgb_off"], dtype=np.int64),
        rgb_len=np.array(recs["rgb_len"], dtype=np.int32),
        depth_off=np.array(recs["depth_off"], dtype=np.int64),
        mask_off=np.array(recs["mask_off"], dtype=np.int64),
        mask_len=np.array(recs["mask_len"], dtype=np.int32),
        normal_off=np.array(recs["normal_off"], dtype=np.int64),
    )

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        if nz_means:
            print(f"[FINAL SIGN CHECK] mean(n_z)={np.mean(nz_means):.4f}", flush=True)
        merge_rank_outputs(out_dir, world_size, val_size=args.val_size, seed=SPLIT_SEED)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
