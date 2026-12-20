# Mobile Metric Depth Distillation Report (MoGe-2 → ~5M Student)

## 1. Model Summary

- **Teacher**: `microsoft/moge-2-vitl-normal` (**330.90 M** params, `num_tokens=1600`)
- **Student (Deploy)**: `MobileMetricDepthNet` (EfficientNet-B0 + LiteASPP + LiteFPN, decoupled log-depth + global scale head, focal-length-free) — **4.375 M** params (**75.6× smaller**)
- **Student (Train, w/ aux normal & FoV heads)**: 4.459 M params
- **Best Checkpoint**: `checkpoints/best_ema_ep45.pt` (stage=stage1, epoch=45, tag=EMA_EP45)
- **ONNX Sizes**: dynamic=`16.70 MB`, static 256×320=`16.69 MB`, static 256×384=`16.69 MB`

## 2. Primary Benchmark vs Original MoGe-2 (Held-out COCO Val, Native Aspect Ratio)

Evaluated on **2000** held-out raw COCO images directly against fresh **MoGe-2-ViT-L-Normal** inference (zero camera focal length input to student):

| Metric | Unaligned Metric (Focal-Free) | Median-Scaled (Relative Geometry) |
|---|---:|---:|
| **AbsRel ↓** | **0.2358** | **0.1512** |
| **SqRel ↓** | 1.5452 | — |
| **RMSE (m) ↓** | 4.239 | — |
| **Log-RMSE ↓** | 0.2876 | — |
| **SILog ↓** | 0.2087 | — |
| **δ < 1.10 ↑** | 28.87% | — |
| **δ < 1.25 (δ1) ↑** | **60.00%** | **80.91%** |
| **δ < 1.25² (δ2) ↑** | 86.14% | — |
| **δ < 1.25³ (δ3) ↑** | 94.87% | — |
| **Median Scale Ratio (pred/teacher)** | 0.9359 (±0.2988) | 1.0000 |
| **Valid/Sky Mask IoU ↑** | **98.68%** | — |

### By Aspect Ratio Bucket

| Bucket | N | AbsRel ↓ | δ1 ↑ | AbsRel (rel) ↓ | δ1 (rel) ↑ | Mask IoU ↑ |
|---|---:|---:|---:|---:|---:|---:|
| landscape | 1426 | 0.2376 | 60.01% | 0.1532 | 80.89% | 98.71% |
| square | 120 | 0.2790 | 49.71% | 0.1462 | 82.30% | 97.88% |
| portrait | 454 | 0.2191 | 62.70% | 0.1461 | 80.61% | 98.88% |

## 3. Multi-Resolution Stress Test (Same Student Weights, Dynamic H×W)

| Resolution (H×W) | AbsRel ↓ | δ1 ↑ | AbsRel (rel) ↓ | δ1 (rel) ↑ | SILog ↓ | Mask IoU ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 160x224 | 0.4373 | 41.93% | 0.1771 | 76.24% | 0.2640 | 98.37% |
| 192x256 | 0.3299 | 54.59% | 0.1634 | 78.87% | 0.2347 | 98.68% |
| 256x320 | 0.2476 | 62.00% | 0.1559 | 79.84% | 0.2158 | 98.82% |
| 256x384 | 0.2567 | 59.25% | 0.1588 | 79.61% | 0.2183 | 98.80% |
| 384x512 | 0.2836 | 40.47% | 0.1571 | 79.13% | 0.2322 | 98.89% |
| 256x256 | 0.2566 | 61.08% | 0.1560 | 79.89% | 0.2200 | 98.85% |
| 270x480 | 0.2864 | 47.10% | 0.1770 | 76.28% | 0.2436 | 98.88% |

## 4. Efficiency & Latency Comparison

| Resolution | Student GFLOPs | Student GPU FP16 (ms) | Teacher GPU FP16 (ms) | Speedup | ORT CPU 4T (ms) | ORT CPU 1T (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 160x224 | 0.717 | 5.917 | — | — | 6.00 | 10.47 |
| 256x320 | 1.636 | 5.787 | 31.95 | **5.5×** | 10.81 | 26.12 |
| 256x384 | 1.963 | 5.846 | — | — | 12.47 | 31.21 |
| 384x512 | 3.923 | 5.488 | 31.81 | **5.8×** | 23.43 | 62.00 |
| 270x480 | 2.642 | 5.655 | — | — | 15.88 | 41.41 |

## 5. ONNX Numerical Parity (PyTorch vs ONNXRuntime)

| Resolution | Max Depth Diff (m) | Max Mask Diff |
|---|---:|---:|
| 192x256 | `0.000167` | `0.000754` |
| 256x320 | `0.007884` | `0.001842` |
| 256x384 | `0.001874` | `0.000788` |
| 320x256 | `0.007170` | `0.002089` |
| 240x320 | `0.000116` | `0.000045` |
| 270x480 | `0.000310` | `0.000457` |

## 6. Visual Comparisons

See `results/vis_compare_0.png` and `results/vis_compare_1.png` (`RGB | MoGe-2 | Student | AbsRel Error`).
