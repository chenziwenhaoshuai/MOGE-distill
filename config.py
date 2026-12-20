"""Global configuration for MoGe-2 -> ~5M mobile metric depth distillation."""
import math
from pathlib import Path

# Remote paths on 192.168.1.106
RAW_COCO_HDD = "/data/Gen6D-main/data/coco/train2017"
RAW_COCO_NVME = "/home/c209/Desktop/czw/dataset/coco_train2017"
CACHE_NVME = "/home/c209/Desktop/czw/dataset/moge2_coco_memcache"
CACHE_SHM = "/dev/shm/moge2_coco_memcache"
PROJECT_DIR = "/home/c209/Desktop/czw/project/depth-distill"
TEACHER_WEIGHTS = f"{PROJECT_DIR}/weights/moge-2-vitl-normal.pt"
CHECKPOINT_DIR = f"{PROJECT_DIR}/checkpoints"
EXPORT_DIR = f"{PROJECT_DIR}/exports"
RESULTS_DIR = f"{PROJECT_DIR}/results"

# Depth quantization range (log-depth stored as uint16)
D_MIN = 0.05
D_MAX = 150.0
LOG_D_MIN = math.log(D_MIN)
LOG_D_MAX = math.log(D_MAX)
LOG_D_RANGE = LOG_D_MAX - LOG_D_MIN

# Teacher labeling settings
TEACHER_NUM_TOKENS = 1600
CACHE_MAX_SIDE = 384
CACHE_MIN_SIDE = 128
CACHE_JPEG_QUALITY = 95
MIN_VALID_RATIO = 0.15
VAL_SIZE = 2000
SPLIT_SEED = 42

# RAM protection ceiling (server has 251 GiB total, must leave >= 56 GB free)
MAX_GLOBAL_RAM_GB = 185.0
SHM_HEADROOM_GB = 25.0

# Aspect ratio bucket definitions (matching w / h)
# 0: landscape, 1: square, 2: portrait
BUCKET_LANDSCAPE = 0
BUCKET_SQUARE = 1
BUCKET_PORTRAIT = 2
BUCKET_NAMES = {0: "landscape", 1: "square", 2: "portrait"}


def get_aspect_bucket(h: int, w: int) -> int:
    ar = w / float(h)
    if ar > 1.15:
        return BUCKET_LANDSCAPE
    elif ar < 0.87:
        return BUCKET_PORTRAIT
    else:
        return BUCKET_SQUARE


# Stage 1 multi-resolution training pools (H, W), all multiples of 32
TRAIN_RES_POOLS_STAGE1 = {
    BUCKET_LANDSCAPE: [
        (160, 224),
        (192, 256),
        (224, 288),
        (224, 320),
        (256, 320),
        (256, 352),
        (256, 384),
        (288, 384),
        (320, 416),
    ],
    BUCKET_SQUARE: [
        (160, 160),
        (192, 192),
        (224, 224),
        (256, 256),
        (288, 288),
        (320, 320),
        (384, 384),
    ],
    BUCKET_PORTRAIT: [
        (224, 160),
        (256, 192),
        (288, 224),
        (320, 224),
        (320, 256),
        (352, 256),
        (384, 256),
        (384, 288),
        (416, 320),
    ],
}

# Stage 2 includes upper resolutions for crisp fine detail
TRAIN_RES_POOLS_STAGE2 = {
    BUCKET_LANDSCAPE: TRAIN_RES_POOLS_STAGE1[BUCKET_LANDSCAPE] + [(384, 512)],
    BUCKET_SQUARE: TRAIN_RES_POOLS_STAGE1[BUCKET_SQUARE],
    BUCKET_PORTRAIT: TRAIN_RES_POOLS_STAGE1[BUCKET_PORTRAIT] + [(512, 384)],
}

# Validation target resolutions per bucket during training
VAL_RES_BY_BUCKET = {
    BUCKET_LANDSCAPE: (256, 320),
    BUCKET_SQUARE: (256, 256),
    BUCKET_PORTRAIT: (320, 256),
}

# Multi-resolution stress test resolutions for final benchmark
STRESS_TEST_RESOLUTIONS = [
    (160, 224),
    (192, 256),
    (256, 320),
    (256, 384),
    (384, 512),
    (256, 256),
    (270, 480),  # 16:9 non-multiple-of-32
]

# ImageNet normalization (also embedded inside student model)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
