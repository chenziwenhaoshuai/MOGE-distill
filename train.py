"""Stage 1 & Stage 2 high-VRAM 4-GPU DDP training with shared /dev/shm RAM cache.

Throughput optimizations:
- torch.channels_last memory format for BF16 Tensor Core efficiency
- Fused AdamW optimizer
- Large per-GPU batch sizes probed to fill ~18-21 GB / 24 GB VRAM
- sqrt batch-size LR scaling relative to global BS=128
- 8 DataLoader workers / GPU reading zero-copy shared /dev/shm memmap
"""
import argparse
import atexit
import json
import math
import os
import signal
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from config import (
    CACHE_NVME,
    CACHE_SHM,
    CHECKPOINT_DIR,
    MAX_GLOBAL_RAM_GB,
    SHM_HEADROOM_GB,
    TRAIN_RES_POOLS_STAGE1,
    TRAIN_RES_POOLS_STAGE2,
    VAL_RES_BY_BUCKET,
    ensure_dir,
)
from dataset import DistributedAspectBucketBatchSampler, InMemoryMoGeDataset
from losses import DistillationLoss
from models.student import MobileMetricDepthNet, count_params_m
from ram_guard import can_fit_shm, check_ram_safe, copy_cache_to_shm, format_ram_status, remove_shm_cache


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.9985):
        self.ema = deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step_decay: float = None):
        d = self.decay if step_decay is None else step_decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.device, v.dtype), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def evaluate(model: torch.nn.Module, val_loader: DataLoader, device: torch.device, world_size: int = 1) -> Dict[str, float]:
    model.eval()
    acc = torch.zeros(12, dtype=torch.float64, device=device)

    for batch in val_loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        gt_log = batch["log_depth"].to(device, non_blocking=True)
        gt_mask = batch["mask"].to(device, non_blocking=True) > 0.5

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(rgb)
        pred_d = out["depth"].float()
        pred_mask = torch.sigmoid(out["mask_logits"].float()) > 0.5

        gt_d = torch.exp(gt_log.float())
        valid = gt_mask & (gt_d > 0.05) & (gt_d < 150.0)
        if not valid.any():
            continue

        acc[8] += (pred_mask & gt_mask).sum().double()
        acc[9] += (pred_mask | gt_mask).sum().double()

        pv = pred_d[valid]
        gv = gt_d[valid]
        ratio = torch.maximum(pv / gv, gv / pv)
        log_diff = torch.log(pv) - torch.log(gv)

        acc[0] += pv.numel()
        acc[1] += (torch.abs(pv - gv) / gv).sum().double()
        acc[2] += (log_diff * log_diff).sum().double()
        acc[5] += (ratio < 1.25).sum().double()
        acc[6] += (ratio < 1.25 ** 2).sum().double()
        acc[7] += (ratio < 1.25 ** 3).sum().double()

        b = rgb.shape[0]
        for i in range(b):
            vi = valid[i]
            if vi.sum() < 32:
                continue
            p_i = pred_d[i][vi]
            g_i = gt_d[i][vi]
            ld = torch.log(p_i) - torch.log(g_i)
            var = (ld * ld).mean() - 0.85 * (ld.mean() ** 2)
            acc[3] += torch.sqrt(var.clamp_min(1e-6)).double()
            acc[4] += 1.0

            scale = torch.median(g_i) / torch.median(p_i).clamp_min(1e-5)
            ps = p_i * scale
            r_s = torch.maximum(ps / g_i, g_i / ps)
            acc[10] += (torch.abs(ps - g_i) / g_i).sum().double()
            acc[11] += (r_s < 1.25).sum().double()

    if world_size > 1:
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)

    pix = max(1.0, float(acc[0].item()))
    n_img = max(1.0, float(acc[4].item()))
    return {
        "abs_rel": float(acc[1].item() / pix),
        "log_rmse": float(math.sqrt(max(0.0, acc[2].item() / pix))),
        "silog": float(acc[3].item() / n_img),
        "d1": float(acc[5].item() / pix),
        "d2": float(acc[6].item() / pix),
        "d3": float(acc[7].item() / pix),
        "mask_iou": float(acc[8].item() / max(1.0, acc[9].item())),
        "abs_rel_med": float(acc[10].item() / pix),
        "d1_med": float(acc[11].item() / pix),
    }


def make_val_loader(cache_dir: str, rank: int, world_size: int, batch_size: int = 64, num_workers: int = 4) -> DataLoader:
    ds = InMemoryMoGeDataset(cache_dir, split="val", is_train=False, res_map=VAL_RES_BY_BUCKET)
    batches = []
    for b_id, (th, tw) in VAL_RES_BY_BUCKET.items():
        idxs = ds.indices[ds.bucket[ds.indices] == b_id]
        my_idxs = idxs[rank::world_size]
        for s in range(0, len(my_idxs), batch_size):
            chunk = my_idxs[s : s + batch_size]
            batches.append([(int(idx), int(th), int(tw)) for idx in chunk])
    return DataLoader(ds, batch_sampler=batches, num_workers=num_workers, pin_memory=True)


def run_stage(
    stage_name: str,
    model_raw: MobileMetricDepthNet,
    cache_dir: str,
    ckpt_dir: Path,
    rank: int,
    world_size: int,
    device: torch.device,
    epochs: int,
    batch_size_per_gpu: int,
    base_lr_enc: float,
    base_lr_dec: float,
    warmup_epochs: float,
    min_lr_ratio: float,
    res_pools: dict,
    criterion: DistillationLoss,
    num_workers: int = 8,
    ema_decay: float = 0.9985,
    max_ram_gb: float = MAX_GLOBAL_RAM_GB,
    resume_state: dict = None,
):
    if resume_state is not None:
        model_raw.load_state_dict(resume_state, strict=True)
        if rank == 0:
            print(f"[{stage_name}] Loaded initial weights from previous best checkpoint", flush=True)

    # sqrt batch-size LR scaling relative to global BS=128
    global_bs = batch_size_per_gpu * world_size
    lr_scale = math.sqrt(max(1.0, float(global_bs) / 128.0))
    lr_enc = base_lr_enc * lr_scale
    lr_dec = base_lr_dec * lr_scale

    ema = ModelEMA(model_raw, decay=ema_decay) if rank == 0 else None
    model = DDP(model_raw, device_ids=[device.index], find_unused_parameters=False) if world_size > 1 else model_raw

    enc_params, dec_params = [], []
    for name, p in model_raw.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder."):
            enc_params.append(p)
        else:
            dec_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": lr_enc, "base_lr": lr_enc},
            {"params": dec_params, "lr": lr_dec, "base_lr": lr_dec},
        ],
        weight_decay=1e-4,
        betas=(0.9, 0.999),
        fused=torch.cuda.is_available(),
    )

    train_ds = InMemoryMoGeDataset(cache_dir, split="train", is_train=True)
    sampler = DistributedAspectBucketBatchSampler(
        train_ds,
        res_pools=res_pools,
        batch_size_per_gpu=batch_size_per_gpu,
        rank=rank,
        world_size=world_size,
        seed=42 if stage_name == "stage1" else 2026,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )
    val_loader = make_val_loader(cache_dir, rank, world_size, batch_size=64, num_workers=min(4, num_workers))

    steps_per_epoch = len(sampler)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(5, int(warmup_epochs * steps_per_epoch))

    def get_lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    best_abs_rel = float("inf")
    overall_best_path = ckpt_dir / "best_overall.pt"
    best_overall_abs_rel = float("inf")
    if rank == 0 and overall_best_path.exists() and resume_state is not None:
        prev = torch.load(overall_best_path, map_location="cpu", weights_only=True)
        best_overall_abs_rel = float(prev.get("val", {}).get("abs_rel", float("inf")))
    global_step = 0
    history = []

    if rank == 0:
        print(
            f"[{stage_name}] Start: epochs={epochs}, steps/epoch={steps_per_epoch}, "
            f"bs/gpu={batch_size_per_gpu}, global_bs={global_bs}, lr_scale={lr_scale:.2f}, "
            f"lr_enc={lr_enc:.2e}, lr_dec={lr_dec:.2e}, workers/gpu={num_workers}, "
            f"cache={cache_dir} | {format_ram_status()}",
            flush=True,
        )

    torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        sampler.set_epoch(epoch)
        model.train()
        running = {}
        n_batches = 0

        for step_in_ep, batch in enumerate(train_loader):
            lr_mult = get_lr_mult(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult

            rgb = batch["rgb"].to(device, non_blocking=True)
            b_gpu = {
                "log_depth": batch["log_depth"].to(device, non_blocking=True),
                "mask": batch["mask"].to(device, non_blocking=True),
                "normal": batch["normal"].to(device, non_blocking=True),
                "fx": batch["fx"].to(device, non_blocking=True),
                "fy": batch["fy"].to(device, non_blocking=True),
                "fov_x": batch["fov_x"].to(device, non_blocking=True),
            }

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(rgb)
                loss, stats = criterion(pred, b_gpu)

            if not torch.isfinite(loss):
                if rank == 0:
                    print(f"[{stage_name}] WARNING non-finite loss at ep={epoch} step={step_in_ep}: {stats}", flush=True)
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_raw.parameters(), max_norm=1.0)
            optimizer.step()

            if ema is not None:
                warm_d = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
                ema.update(model_raw, step_decay=warm_d)

            for k, v in stats.items():
                running[k] = running.get(k, 0.0) + v
            n_batches += 1
            global_step += 1

            log_every = max(25, steps_per_epoch // 4)
            if (step_in_ep + 1) == 10 or (step_in_ep + 1) % log_every == 0 or (step_in_ep + 1) == steps_per_epoch:
                check_ram_safe(limit_gb=max_ram_gb, context=f"{stage_name} ep{epoch} step{step_in_ep+1}")
                if rank == 0:
                    dt = time.time() - t0
                    ips = ((step_in_ep + 1) * global_bs) / max(dt, 1e-3)
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    print(
                        f"  [{stage_name} ep {epoch}/{epochs} {step_in_ep+1}/{steps_per_epoch}] "
                        f"loss={running['total']/n_batches:.4f} abs={running['abs']/n_batches:.4f} "
                        f"grad={running['grad']/n_batches:.4f} vn={running['virt_n']/n_batches:.4f} "
                        f"lr={optimizer.param_groups[1]['lr']:.2e} | {ips:.0f} img/s | "
                        f"peakVRAM={vram_gb:.1f}GB | {format_ram_status()}",
                        flush=True,
                    )

        val_m = evaluate(model_raw, val_loader, device, world_size=world_size)
        dt_ep = time.time() - t0

        ema_m = None
        if rank == 0 and ema is not None and (epoch % 2 == 0 or epoch == epochs or epoch == 1):
            single_val_loader = make_val_loader(cache_dir, rank=0, world_size=1, batch_size=64, num_workers=0)
            ema_m = evaluate(ema.ema, single_val_loader, device, world_size=1)

        if rank == 0:
            avg_loss = {k: v / max(1, n_batches) for k, v in running.items()}
            chosen_m = ema_m if ema_m is not None else val_m
            tag = "EMA" if ema_m is not None else "RAW"
            print(
                f"[{stage_name} EP {epoch:02d}/{epochs}] {dt_ep:.1f}s | loss={avg_loss.get('total', 0):.4f} "
                f"(abs={avg_loss.get('abs', 0):.4f}, si={avg_loss.get('si', 0):.4f}, grad={avg_loss.get('grad', 0):.4f}, "
                f"auxN={avg_loss.get('aux_n', 0):.4f}, virtN={avg_loss.get('virt_n', 0):.4f}, mask={avg_loss.get('mask', 0):.4f}) | "
                f"VAL[{tag}] AbsRel={chosen_m['abs_rel']:.4f} d1={chosen_m['d1']:.4f} d2={chosen_m['d2']:.4f} "
                f"SILog={chosen_m['silog']:.4f} MaskIoU={chosen_m['mask_iou']:.4f} | "
                f"Rel(med) AbsRel={chosen_m['abs_rel_med']:.4f} d1={chosen_m['d1_med']:.4f} | {format_ram_status()}",
                flush=True,
            )

            rec = {"epoch": epoch, "stage": stage_name, "train": avg_loss, "val_raw": val_m, "val_ema": ema_m}
            history.append(rec)
            with open(ckpt_dir / f"{stage_name}_history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

            torch.save(
                {
                    "epoch": epoch,
                    "stage": stage_name,
                    "model": model_raw.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "val": chosen_m,
                },
                ckpt_dir / f"{stage_name}_last.pt",
            )
            if chosen_m["abs_rel"] < best_abs_rel:
                best_abs_rel = chosen_m["abs_rel"]
                best_sd = ema.ema.state_dict() if ema_m is not None else model_raw.state_dict()
                torch.save(
                    {"epoch": epoch, "stage": stage_name, "model": best_sd, "val": chosen_m, "tag": tag},
                    ckpt_dir / f"{stage_name}_best.pt",
                )
                if best_abs_rel < best_overall_abs_rel:
                    best_overall_abs_rel = best_abs_rel
                    torch.save(
                        {"epoch": epoch, "stage": stage_name, "model": best_sd, "val": chosen_m, "tag": tag},
                        overall_best_path,
                    )
                print(f"  --> NEW BEST {stage_name}: AbsRel={best_abs_rel:.4f} (d1={chosen_m['d1']:.4f}, {tag})", flush=True)

        if world_size > 1:
            dist.barrier()

    best_sd = None
    if rank == 0:
        bpath = ckpt_dir / f"{stage_name}_best.pt"
        if bpath.exists():
            best_sd = torch.load(bpath, map_location="cpu", weights_only=True)["model"]
    return best_sd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_nvme", type=str, default=CACHE_NVME)
    parser.add_argument("--cache_shm", type=str, default=CACHE_SHM)
    parser.add_argument("--ckpt_dir", type=str, default=CHECKPOINT_DIR)
    parser.add_argument("--stage1_epochs", type=int, default=45)
    parser.add_argument("--stage2_epochs", type=int, default=12)
    parser.add_argument("--stage1_bs", type=int, default=64, help="Per-GPU batch size for Stage 1")
    parser.add_argument("--stage2_bs", type=int, default=48, help="Per-GPU batch size for Stage 2")
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--normal_z_sign", type=float, default=-1.0)
    parser.add_argument("--max_ram_gb", type=float, default=MAX_GLOBAL_RAM_GB)
    parser.add_argument("--no_shm", action="store_true")
    parser.add_argument("--keep_shm", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--no_pretrained", action="store_true")
    args = parser.parse_args()

    if args.no_pretrained:
        args.pretrained = False

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world_size, local_rank = 0, 1, 0

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    # Keep False: variable multi-resolution batches would trigger repeated cuDNN autotuning overhead
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt_dir = ensure_dir(args.ckpt_dir)

    active_cache = [args.cache_nvme]
    used_shm = [False]
    if rank == 0 and not args.no_shm:
        ok, reason = can_fit_shm(args.cache_nvme, limit_gb=args.max_ram_gb, headroom_gb=SHM_HEADROOM_GB)
        print(f"[SHM CHECK] ok={ok} | {reason}", flush=True)
        if ok:
            t0 = time.time()
            print(f"[SHM] Copying {args.cache_nvme} -> {args.cache_shm} ...", flush=True)
            copy_cache_to_shm(args.cache_nvme, args.cache_shm)
            print(f"[SHM] Done in {time.time() - t0:.1f}s | {format_ram_status()}", flush=True)
            active_cache[0] = args.cache_shm
            used_shm[0] = True
        else:
            print("[SHM] Falling back to NVMe mmap (safe under RAM ceiling).", flush=True)

    if world_size > 1:
        obj = [active_cache[0]]
        dist.broadcast_object_list(obj, src=0)
        active_cache[0] = obj[0]

    def _cleanup():
        if rank == 0 and used_shm[0] and not args.keep_shm:
            print(f"[SHM CLEANUP] Removing {args.cache_shm} ...", flush=True)
            remove_shm_cache(args.cache_shm)

    if rank == 0 and not args.keep_shm:
        atexit.register(_cleanup)
        signal.signal(signal.SIGTERM, lambda *_: (_cleanup(), exit(143)))

    s1_epochs = 2 if args.smoke_test else args.stage1_epochs
    s2_epochs = 1 if args.smoke_test else args.stage2_epochs
    s1_bs = 8 if args.smoke_test else args.stage1_bs
    s2_bs = 8 if args.smoke_test else args.stage2_bs
    workers = 0 if args.smoke_test else args.num_workers

    model_raw = MobileMetricDepthNet(pretrained=args.pretrained, deploy_mode=False).to(device=device)
    if rank == 0:
        dep_m = model_raw.to_deploy()
        print(
            f"[MODEL] MobileMetricDepthNet (NCHW + BF16 + fused AdamW) | "
            f"train={count_params_m(model_raw):.3f}M | deploy={count_params_m(dep_m):.3f}M | "
            f"normal_z_sign={args.normal_z_sign}",
            flush=True,
        )
        del dep_m

    crit_s1 = DistillationLoss(
        w_abs=1.0, w_si=0.5, w_grad=0.5, w_aux_normal=0.25,
        w_virt_normal=0.25, w_mask=0.2, w_fov=0.1, normal_z_sign=args.normal_z_sign,
    )
    run_stage(
        stage_name="stage1",
        model_raw=model_raw,
        cache_dir=active_cache[0],
        ckpt_dir=ckpt_dir,
        rank=rank,
        world_size=world_size,
        device=device,
        epochs=s1_epochs,
        batch_size_per_gpu=s1_bs,
        base_lr_enc=3e-4,
        base_lr_dec=1e-3,
        warmup_epochs=2.0,
        min_lr_ratio=0.03,
        res_pools=TRAIN_RES_POOLS_STAGE1,
        criterion=crit_s1,
        num_workers=workers,
        ema_decay=0.9985,
        max_ram_gb=args.max_ram_gb,
    )

    if s2_epochs > 0:
        bpath = ckpt_dir / "stage1_best.pt"
        if world_size > 1:
            dist.barrier()
        best_s1 = torch.load(bpath, map_location="cpu", weights_only=True)["model"]
        crit_s2 = DistillationLoss(
            w_abs=1.0, w_si=0.5, w_grad=1.0, w_aux_normal=0.25,
            w_virt_normal=0.45, w_mask=0.2, w_fov=0.1, normal_z_sign=args.normal_z_sign,
        )
        run_stage(
            stage_name="stage2",
            model_raw=model_raw,
            cache_dir=active_cache[0],
            ckpt_dir=ckpt_dir,
            rank=rank,
            world_size=world_size,
            device=device,
            epochs=s2_epochs,
            batch_size_per_gpu=s2_bs,
            base_lr_enc=8e-5,
            base_lr_dec=2.5e-4,
            warmup_epochs=1.0,
            min_lr_ratio=0.05,
            res_pools=TRAIN_RES_POOLS_STAGE2,
            criterion=crit_s2,
            num_workers=workers,
            ema_decay=0.999,
            max_ram_gb=args.max_ram_gb,
            resume_state=best_s1,
        )

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
