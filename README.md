# MOGE-distill

Distilling [MoGe-2](https://github.com/microsoft/MoGe) (`moge-2-vitl-normal`, 330.90M params) into a **4.375M-parameter**, focal-length-free metric depth model for fast on-device inference (e.g. Samsung phones). Variable input resolution and aspect ratio are supported.

## Student model (`models/student.py`)

`MobileMetricDepthNet`: EfficientNet-B0 encoder (ImageNet pretrained) + LiteASPP neck + LiteFPN decoder.
- Relative log-depth head (zero-centered per image) + global log-scale head, so absolute scale does not require camera intrinsics.
- Valid / sky mask head.
- Training-only auxiliary heads (surface normal, FoV) are stripped in `to_deploy()`.
- Deploy input: float RGB in `[0, 1]`, shape `(B, 3, H, W)`, any H/W. ImageNet normalization is built in. Output: `depth` (metres) and `mask_prob`.

## Method

1. **Offline teacher labels** (`prepare_labels.py`): MoGe-2 labels all of COCO train2017 (117,300 valid images; 115,300 train / 2,000 val), stored as flat binary shards (RGB JPEG, uint16 log-depth, bit-packed mask, int8 half-res normals).
2. **Training** (`train.py`, `dataset.py`, `losses.py`): 4-GPU DDP, BF16, multi-resolution aspect-bucketed batches (all ranks share the same H×W per step), cache mmap'd from `/dev/shm`. Loss: log SmoothL1 + SILog + multi-scale gradient + auxiliary normal + virtual normal (from predicted depth and teacher intrinsics) + mask BCE/Dice + FoV.
   Stage 1: 45 epochs. Stage 2: 12 epochs (higher-res, stronger gradient/normal weights).
3. **Selected checkpoint**: Stage 1 EMA, epoch 45 (Stage 2 did not improve validation, see `results/*_history.json`).

## Results vs. original MoGe-2

2,000 held-out COCO images, native aspect ratio (long side 384), student gets no focal length. Full details in [`results/REPORT.md`](results/REPORT.md).

| Metric | Unaligned metric | Median-scaled |
|---|---:|---:|
| AbsRel | 0.2358 | 0.1512 |
| δ1 | 60.00% | 80.91% |
| δ2 / δ3 | 86.14% / 94.87% | – |
| SILog | 0.2087 | – |
| Mask IoU | 98.68% | – |

| | MoGe-2 ViT-L | Student |
|---|---:|---:|
| Params | 330.90M | 4.375M |
| GPU FP16, 256×320 | 31.95 ms | 5.79 ms |
| GFLOPs, 256×320 | – | 1.636 |
| ONNX CPU 4 threads, 256×320 | – | 10.81 ms |

Resolution sweep: best absolute scale at 256×256 to 256×384 (δ1 59–62%). Relative geometry stays stable from 160×224 to 384×512 (Rel δ1 76–80%), but absolute scale drifts at very small or large inputs (δ1 42% at 160×224, 40% at 384×512). Recommended input short side: 224–320.

## Files

| Path | Content |
|---|---|
| `checkpoints/student_deploy.pt` | Deploy weights (state_dict of `MobileMetricDepthNet(deploy_mode=True)`) |
| `checkpoints/best_ema_ep45.pt` | Full training checkpoint (with auxiliary heads) |
| `exports/*.onnx` | Dynamic-shape and static 256×320 / 256×384 ONNX (opset 17) |
| `results/` | Report, JSON metrics, visual comparisons, training histories and log |

## Usage

```python
import torch
from models.student import MobileMetricDepthNet

m = MobileMetricDepthNet(pretrained=False, deploy_mode=True)
m.load_state_dict(torch.load("checkpoints/student_deploy.pt", map_location="cpu"))
m.eval()
depth, mask_prob = m(torch.rand(1, 3, 256, 320))  # RGB in [0, 1]
```

ONNX: input `rgb`, outputs `depth`, `mask_prob`.

Pipeline (paths in `config.py` point to the original server layout; edit before reuse):
```bash
torchrun --nproc_per_node=4 prepare_labels.py --batch_size 32
torchrun --nproc_per_node=4 train.py --stage1_bs 64 --stage2_bs 48 --num_workers 6
python export_and_eval.py --ckpt checkpoints/best_ema_ep45.pt
```

## Known limitations

- Absolute scale is the main error source (no focal length input; COCO mixes many lenses).
- Only COCO images were used. Indoor, close-range and phone-camera data would likely help more than additional COCO images.
- `train.py`: do not use `channels_last` here (stalls on PyTorch 2.8 + cuDNN 9 with variable shapes).
- The student mimics MoGe-2 predictions, not ground-truth depth, so its errors add to the teacher's.
