"""RAM monitoring and safety guard to respect the 200 GB global ceiling."""
import os
import shutil
from pathlib import Path
from typing import Tuple


def get_ram_info_gb() -> Tuple[float, float, float]:
    """Return (total_gb, used_gb, avail_gb) computed from /proc/meminfo."""
    mem = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                key = parts[0].rstrip(":")
                mem[key] = int(parts[1])  # kB
    total_kb = mem.get("MemTotal", 0)
    avail_kb = mem.get("MemAvailable", mem.get("MemFree", 0))
    total_gb = total_kb / (1024.0 * 1024.0)
    avail_gb = avail_kb / (1024.0 * 1024.0)
    used_gb = total_gb - avail_gb
    return total_gb, used_gb, avail_gb


def format_ram_status() -> str:
    total_gb, used_gb, avail_gb = get_ram_info_gb()
    return f"RAM used={used_gb:.1f}/{total_gb:.1f} GB (avail={avail_gb:.1f} GB)"


def check_ram_safe(limit_gb: float = 185.0, context: str = "") -> float:
    """Raise RuntimeError if global used RAM reaches or exceeds limit_gb."""
    total_gb, used_gb, avail_gb = get_ram_info_gb()
    if used_gb >= limit_gb:
        msg = (
            f"[RAM GUARD] Global RAM exceeded limit! "
            f"used={used_gb:.1f} GB >= limit={limit_gb:.1f} GB "
            f"(total={total_gb:.1f} GB, avail={avail_gb:.1f} GB) "
            f"context={context}"
        )
        raise RuntimeError(msg)
    return used_gb


def dir_size_gb(path: str) -> float:
    total_bytes = 0
    p = Path(path)
    if not p.exists():
        return 0.0
    for item in p.rglob("*"):
        if item.is_file():
            total_bytes += item.stat().st_size
    return total_bytes / (1024.0 ** 3)


def can_fit_shm(cache_dir: str, limit_gb: float = 185.0, headroom_gb: float = 25.0) -> Tuple[bool, str]:
    """Check whether copying cache_dir into /dev/shm keeps global RAM < limit_gb."""
    if not os.path.isdir("/dev/shm"):
        return False, "/dev/shm does not exist"
    total_gb, used_gb, avail_gb = get_ram_info_gb()
    cache_gb = dir_size_gb(cache_dir)
    shm_stat = shutil.disk_usage("/dev/shm")
    shm_free_gb = shm_stat.free / (1024.0 ** 3)
    projected_gb = used_gb + cache_gb + headroom_gb
    ok = (cache_gb > 0.0) and (cache_gb + 2.0 < shm_free_gb) and (projected_gb < limit_gb)
    reason = (
        f"cache={cache_gb:.2f} GB, used={used_gb:.1f} GB, "
        f"projected(+{headroom_gb:.0f}GB headroom)={projected_gb:.1f} GB, "
        f"limit={limit_gb:.1f} GB, shm_free={shm_free_gb:.1f} GB"
    )
    return ok, reason


def copy_cache_to_shm(src_dir: str, dst_dir: str, files=("rgb.bin", "depth.bin", "mask.bin", "normal.bin", "meta.npz")) -> None:
    """Copy packed binary cache files to /dev/shm atomically per file."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for fname in files:
        sfile = src / fname
        dfile = dst / fname
        if not sfile.exists():
            raise FileNotFoundError(f"Missing cache file: {sfile}")
        if dfile.exists() and dfile.stat().st_size == sfile.stat().st_size:
            continue
        tmp = dst / f".{fname}.tmp"
        with open(sfile, "rb") as rf, open(tmp, "wb") as wf:
            shutil.copyfileobj(rf, wf, length=16 * 1024 * 1024)
        os.replace(tmp, dfile)
        # Re-check safety after each file
        check_ram_safe(context=f"copy_cache_to_shm({fname})")


def remove_shm_cache(dst_dir: str) -> None:
    if dst_dir and dst_dir.startswith("/dev/shm/") and os.path.exists(dst_dir):
        shutil.rmtree(dst_dir, ignore_errors=True)
