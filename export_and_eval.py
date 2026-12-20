"""Export distilled student to deployable PyTorch/ONNX & benchmark vs original MoGe-2.

Exports:
- checkpoints/student_deploy.pt (auxiliary heads stripped)
- exports/mobile_metric_depth_dynamic.onnx (dynamic H, W)
- exports/mobile_metric_depth_256x320.onnx (static NPU-friendly)
- exports/mobile_metric_depth_256x384.onnx (static NPU-friendly)

Evaluates against original MoGe-2-ViT-L-Normal (331M) on fresh raw COCO val images:
- Primary native-aspect eval (all 2,000 held-out val images)
- 7-resolution stress test (400 stratified val images, including 270x480 non-multiple-of-32)
- GPU FP16/FP32 & ONNXRuntime CPU latency + params + GFLOPs comparison
- Visual comparison grids (RGB | MoGe-2 | Student | AbsRel Error Map)
- Structured results/eval_results.json and results/REPORT.md
"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

from config import (
    BUCKET_NAMES,
    CACHE_MAX_SIDE,
    CACHE_MIN_SIDE,
    CACHE_NVME,
    CHECKPOINT_DIR,
    D_MAX,
    D_MIN,
    EXPORT_DIR,
    RAW_COCO_NVME,
    RESULTS_DIR,
    STRESS_TEST_RESOLUTIONS,
    TEACHER_NUM_TOKENS,
    TEACHER_WEIGHTS,
    ensure_dir,
)
from models.student import MobileMetricDepthNet, count_params_m


def compute_metrics_arrays(pred_d: np.ndarray, gt_d: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    p = pred_d[valid].astype(np.float64)
    g = gt_d[valid].astype(np.float64)
    if p.size == 0:
        return {}
    p = np.clip(p, D_MIN, D_MAX)
    g = np.clip(g, D_MIN, D_MAX)
    abs_diff = np.abs(p - g)
    ratio = np.maximum(p / g, g / p)
    ld = np.log(p) - np.log(g)
    var = max(1e-8, float(np.mean(ld * ld) - 0.85 * (np.mean(ld) ** 2)))

    scale = float(np.median(g) / max(np.median(p), 1e-6))
    ps = p * scale
    rs = np.maximum(ps / g, g / ps)

    return {
        "n_pix": int(p.size),
        "abs_rel": float(np.mean(abs_diff / g)),
        "sq_rel": float(np.mean((abs_diff ** 2) / g)),
        "rmse": float(np.sqrt(np.mean(abs_diff ** 2))),
        "log_rmse": float(np.sqrt(np.mean(ld * ld))),
        "silog": float(np.sqrt(var)),
        "d_110": float(np.mean(ratio < 1.10)),
        "d1": float(np.mean(ratio < 1.25)),
        "d2": float(np.mean(ratio < 1.25 ** 2)),
        "d3": float(np.mean(ratio < 1.25 ** 3)),
        "med_scale_ratio": float(np.median(p / g)),
        "abs_rel_rel": float(np.mean(np.abs(ps - g) / g)),
        "d1_rel": float(np.mean(rs < 1.25)),
    }


def aggregate_metrics(per_img: List[Dict[str, float]], mask_inter: int, mask_union: int) -> Dict[str, float]:
    keys = [
        "abs_rel",
        "sq_rel",
        "rmse",
        "log_rmse",
        "silog",
        "d_110",
        "d1",
        "d2",
        "d3",
        "med_scale_ratio",
        "abs_rel_med_std",
        "abs_rel_rel",
        "d1_rel",
    ]
    out = {"n_images": len(per_img)}
    for k in keys:
        if k == "abs_rel_med_std":
            vals = [m["med_scale_ratio"] for m in per_img if "med_scale_ratio" in m]
            out[k] = float(np.std(vals)) if vals else 0.0
            continue
        vals = [m[k] for m in per_img if k in m]
        out[k] = float(np.mean(vals)) if vals else 0.0
    out["mask_iou"] = float(mask_inter / max(1, mask_union))
    return out


def compute_native_hw(orig_h: int, orig_w: int, max_side: int = CACHE_MAX_SIDE) -> Tuple[int, int]:
    scale = float(max_side) / float(max(orig_h, orig_w))
    h = max(CACHE_MIN_SIDE, min(max_side, int(round(orig_h * scale / 16.0)) * 16))
    w = max(CACHE_MIN_SIDE, min(max_side, int(round(orig_w * scale / 16.0)) * 16))
    return h, w


def estimate_gflops(model: torch.nn.Module, h: int, w: int) -> float:
    """Estimate GFLOPs (2 * MACs) for Conv2d and Linear layers via forward hooks."""
    macs = [0.0]
    hooks = []

    def conv_hook(m, inp, out):
        b, c_out, oh, ow = out.shape
        k_h, k_w = m.kernel_size
        c_in = m.in_channels // m.groups
        macs[0] += float(b * c_out * oh * ow * c_in * k_h * k_w)

    def lin_hook(m, inp, out):
        macs[0] += float(inp[0].shape[0] * m.in_features * m.out_features)

    for mod in model.modules():
        if isinstance(mod, torch.nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, torch.nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))

    device = next(model.parameters()).device
    x = torch.rand(1, 3, h, w, device=device)
    with torch.no_grad():
        model(x)

    for hk in hooks:
        hk.remove()
    return (2.0 * macs[0]) / 1e9


def export_onnx_models(deploy_model: MobileMetricDepthNet, export_dir: Path) -> Dict[str, Dict]:
    deploy_cpu = deploy_model.to("cpu").eval()
    results = {}

    # 1) Dynamic ONNX
    dyn_path = export_dir / "mobile_metric_depth_dynamic.onnx"
    dummy = torch.rand(1, 3, 256, 320, dtype=torch.float32)
    torch.onnx.export(
        deploy_cpu,
        dummy,
        str(dyn_path),
        opset_version=17,
        input_names=["rgb"],
        output_names=["depth", "mask_prob"],
        dynamic_axes={
            "rgb": {0: "batch", 2: "height", 3: "width"},
            "depth": {0: "batch", 2: "height", 3: "width"},
            "mask_prob": {0: "batch", 2: "height", 3: "width"},
        },
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(dyn_path))

    # Parity check across 6 resolutions including non-multiples of 32
    sess_dyn = ort.InferenceSession(str(dyn_path), providers=["CPUExecutionProvider"])
    parity = {}
    for (h, w) in [(192, 256), (256, 320), (256, 384), (320, 256), (240, 320), (270, 480)]:
        x = torch.rand(1, 3, h, w, dtype=torch.float32)
        with torch.no_grad():
            pt_d, pt_m = deploy_cpu(x)
        ort_d, ort_m = sess_dyn.run(None, {"rgb": x.numpy()})
        diff_d = float(np.max(np.abs(pt_d.numpy() - ort_d)))
        diff_m = float(np.max(np.abs(pt_m.numpy() - ort_m)))
        parity[f"{h}x{w}"] = {"max_diff_depth": diff_d, "max_diff_mask": diff_m}
    results["dynamic"] = {
        "path": str(dyn_path),
        "size_mb": dyn_path.stat().st_size / (1024 ** 2),
        "parity": parity,
    }

    # 2) Static NPU-friendly ONNX models
    for (h, w) in [(256, 320), (256, 384)]:
        spath = export_dir / f"mobile_metric_depth_{h}x{w}.onnx"
        dummy_s = torch.rand(1, 3, h, w, dtype=torch.float32)
        torch.onnx.export(
            deploy_cpu,
            dummy_s,
            str(spath),
            opset_version=17,
            input_names=["rgb"],
            output_names=["depth", "mask_prob"],
            do_constant_folding=True,
            dynamo=False,
        )
        onnx.checker.check_model(str(spath))
        sess_s = ort.InferenceSession(str(spath), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_d, _ = deploy_cpu(dummy_s)
        ort_d, _ = sess_s.run(None, {"rgb": dummy_s.numpy()})
        diff_s = float(np.max(np.abs(pt_d.numpy() - ort_d)))
        results[f"static_{h}x{w}"] = {
            "path": str(spath),
            "size_mb": spath.stat().st_size / (1024 ** 2),
            "max_diff_depth": diff_s,
        }
    return results


def colorize_depth(depth: np.ndarray, valid: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Colorize metric depth consistently in log-space using TURBO colormap."""
    ld = np.log(np.clip(depth, vmin, vmax))
    norm = (ld - math.log(vmin)) / max(1e-6, math.log(vmax) - math.log(vmin))
    norm = np.clip(norm, 0.0, 1.0)
    # Near = warm/bright (invert so close stands out)
    u8 = np.round((1.0 - norm) * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~valid] = 0
    return vis


def colorize_error(abs_rel_map: np.ndarray, valid: np.ndarray, cap: float = 0.5) -> np.ndarray:
    norm = np.clip(abs_rel_map / cap, 0.0, 1.0)
    u8 = np.round(norm * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    vis[~valid] = 0
    return vis


def save_visual_grid(samples: List[dict], out_path: Path):
    """Save grid of RGB | MoGe-2 Depth | Student Depth | AbsRel Error (cap=0.5)."""
    rows = []
    th, tw = 240, 320
    for s in samples:
        rgb_bgr = cv2.cvtColor(cv2.resize(s["rgb"], (tw, th)), cv2.COLOR_RGB2BGR)
        gt = cv2.resize(s["gt_d"], (tw, th), interpolation=cv2.INTER_NEAREST)
        pr = cv2.resize(s["pred_d"], (tw, th), interpolation=cv2.INTER_LINEAR)
        vm = cv2.resize(s["valid"].astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0

        vals = gt[vm]
        vmin = max(D_MIN, float(np.percentile(vals, 2))) if vals.size > 0 else 0.5
        vmax = min(D_MAX, max(vmin + 0.5, float(np.percentile(vals, 98)))) if vals.size > 0 else 10.0

        gt_vis = colorize_depth(gt, vm, vmin, vmax)
        pr_vis = colorize_depth(pr, vm, vmin, vmax)
        err_map = np.abs(pr - gt) / np.maximum(gt, D_MIN)
        err_vis = colorize_error(err_map, vm, cap=0.5)

        cv2.putText(rgb_bgr, f"{s['name']} ({s['h']}x{s['w']})", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(gt_vis, f"MoGe-2 [{vmin:.1f}-{vmax:.1f}m]", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(pr_vis, f"Student AbsRel={s['abs_rel']:.3f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(err_vis, "AbsRel Err (0-0.5)", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        row = np.concatenate([rgb_bgr, gt_vis, pr_vis, err_vis], axis=1)
        rows.append(row)

    grid = np.concatenate(rows, axis=0)
    cv2.imwrite(str(out_path), grid)


def benchmark_latency(deploy_model: MobileMetricDepthNet, teacher, onnx_dyn_path: Path, device: torch.device) -> Dict:
    bench = {"student_gpu_ms": {}, "teacher_gpu_ms": {}, "student_onnx_cpu_ms": {}, "student_gflops": {}}

    deploy_gpu = deploy_model.to(device).eval()

    # GPU latency for Student across resolutions
    for (h, w) in [(160, 224), (256, 320), (256, 384), (384, 512), (270, 480)]:
        x = torch.rand(1, 3, h, w, device=device)
        bench["student_gflops"][f"{h}x{w}"] = round(estimate_gflops(deploy_gpu, h, w), 3)
        res_entry = {}
        for prec in ("fp32", "fp16"):
            # Warmup
            for _ in range(15):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(prec == "fp16")):
                    deploy_gpu(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 60
            for _ in range(iters):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(prec == "fp16")):
                    deploy_gpu(x)
            torch.cuda.synchronize()
            res_entry[prec] = round((time.perf_counter() - t0) / iters * 1000.0, 3)
        bench["student_gpu_ms"][f"{h}x{w}"] = res_entry

    # ONNXRuntime CPU latency (4-thread and 1-thread)
    for n_threads in (4, 1):
        so = ort.SessionOptions()
        so.intra_op_num_threads = n_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_dyn_path), sess_options=so, providers=["CPUExecutionProvider"])
        t_dict = {}
        for (h, w) in [(160, 224), (256, 320), (256, 384), (384, 512), (270, 480)]:
            x_np = np.random.rand(1, 3, h, w).astype(np.float32)
            for _ in range(5):
                sess.run(None, {"rgb": x_np})
            iters = 20 if n_threads == 4 else 10
            t0 = time.perf_counter()
            for _ in range(iters):
                sess.run(None, {"rgb": x_np})
            t_dict[f"{h}x{w}"] = round((time.perf_counter() - t0) / iters * 1000.0, 2)
        bench["student_onnx_cpu_ms"][f"{n_threads}_threads"] = t_dict

    # Teacher GPU latency (original MoGe-2-ViT-L-Normal)
    if teacher is not None:
        for (h, w) in [(256, 320), (384, 512)]:
            x = torch.rand(3, h, w, device=device)
            for _ in range(5):
                teacher.infer(x, num_tokens=TEACHER_NUM_TOKENS, apply_mask=False, use_fp16=True)
            torch.cuda.synchronize()
            iters = 15
            t0 = time.perf_counter()
            for _ in range(iters):
                teacher.infer(x, num_tokens=TEACHER_NUM_TOKENS, apply_mask=False, use_fp16=True)
            torch.cuda.synchronize()
            bench["teacher_gpu_ms"][f"{h}x{w}"] = {"fp16": round((time.perf_counter() - t0) / iters * 1000.0, 2)}

    return bench


def write_markdown_report(results: Dict, out_path: Path):
    s_info = results["model_info"]
    prim = results["primary_native_eval"]
    multi = results["multi_res_stress_eval"]
    lat = results["latency_and_efficiency"]

    lines = [
        "# Mobile Metric Depth Distillation Report (MoGe-2 → ~5M Student)",
        "",
        "## 1. Model Summary",
        "",
        f"- **Teacher**: `microsoft/moge-2-vitl-normal` (**{s_info['teacher_params_m']:.2f} M** params, `num_tokens={TEACHER_NUM_TOKENS}`)",
        f"- **Student (Deploy)**: `MobileMetricDepthNet` (EfficientNet-B0 + LiteASPP + LiteFPN, decoupled log-depth + global scale head, focal-length-free) — **{s_info['student_deploy_params_m']:.3f} M** params (**{s_info['param_reduction_x']:.1f}× smaller**)",
        f"- **Student (Train, w/ aux normal & FoV heads)**: {s_info['student_train_params_m']:.3f} M params",
        f"- **Best Checkpoint**: `{s_info['checkpoint']}` (stage={s_info['best_stage']}, epoch={s_info['best_epoch']}, tag={s_info['best_tag']})",
        f"- **ONNX Sizes**: dynamic=`{results['onnx']['dynamic']['size_mb']:.2f} MB`, static 256×320=`{results['onnx']['static_256x320']['size_mb']:.2f} MB`, static 256×384=`{results['onnx']['static_256x384']['size_mb']:.2f} MB`",
        "",
        "## 2. Primary Benchmark vs Original MoGe-2 (Held-out COCO Val, Native Aspect Ratio)",
        "",
        f"Evaluated on **{prim['n_images']}** held-out raw COCO images directly against fresh **MoGe-2-ViT-L-Normal** inference (zero camera focal length input to student):",
        "",
        "| Metric | Unaligned Metric (Focal-Free) | Median-Scaled (Relative Geometry) |",
        "|---|---:|---:|",
        f"| **AbsRel ↓** | **{prim['abs_rel']:.4f}** | **{prim['abs_rel_rel']:.4f}** |",
        f"| **SqRel ↓** | {prim['sq_rel']:.4f} | — |",
        f"| **RMSE (m) ↓** | {prim['rmse']:.3f} | — |",
        f"| **Log-RMSE ↓** | {prim['log_rmse']:.4f} | — |",
        f"| **SILog ↓** | {prim['silog']:.4f} | — |",
        f"| **δ < 1.10 ↑** | {prim['d_110']*100:.2f}% | — |",
        f"| **δ < 1.25 (δ1) ↑** | **{prim['d1']*100:.2f}%** | **{prim['d1_rel']*100:.2f}%** |",
        f"| **δ < 1.25² (δ2) ↑** | {prim['d2']*100:.2f}% | — |",
        f"| **δ < 1.25³ (δ3) ↑** | {prim['d3']*100:.2f}% | — |",
        f"| **Median Scale Ratio (pred/teacher)** | {prim['med_scale_ratio']:.4f} (±{prim['abs_rel_med_std']:.4f}) | 1.0000 |",
        f"| **Valid/Sky Mask IoU ↑** | **{prim['mask_iou']*100:.2f}%** | — |",
        "",
        "### By Aspect Ratio Bucket",
        "",
        "| Bucket | N | AbsRel ↓ | δ1 ↑ | AbsRel (rel) ↓ | δ1 (rel) ↑ | Mask IoU ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for b_name, bm in results["primary_by_bucket"].items():
        lines.append(
            f"| {b_name} | {bm['n_images']} | {bm['abs_rel']:.4f} | {bm['d1']*100:.2f}% | "
            f"{bm['abs_rel_rel']:.4f} | {bm['d1_rel']*100:.2f}% | {bm['mask_iou']*100:.2f}% |"
        )

    lines += [
        "",
        "## 3. Multi-Resolution Stress Test (Same Student Weights, Dynamic H×W)",
        "",
        "| Resolution (H×W) | AbsRel ↓ | δ1 ↑ | AbsRel (rel) ↓ | δ1 (rel) ↑ | SILog ↓ | Mask IoU ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r_key, rm in multi.items():
        lines.append(
            f"| {r_key} | {rm['abs_rel']:.4f} | {rm['d1']*100:.2f}% | {rm['abs_rel_rel']:.4f} | "
            f"{rm['d1_rel']*100:.2f}% | {rm['silog']:.4f} | {rm['mask_iou']*100:.2f}% |"
        )

    lines += [
        "",
        "## 4. Efficiency & Latency Comparison",
        "",
        "| Resolution | Student GFLOPs | Student GPU FP16 (ms) | Teacher GPU FP16 (ms) | Speedup | ORT CPU 4T (ms) | ORT CPU 1T (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r_key, gflops in lat["student_gflops"].items():
        sgpu = lat["student_gpu_ms"][r_key]["fp16"]
        tgpu = lat["teacher_gpu_ms"].get(r_key, {}).get("fp16", None)
        t_str = f"{tgpu:.2f}" if tgpu is not None else "—"
        sp_str = f"**{tgpu/sgpu:.1f}×**" if tgpu is not None else "—"
        c4 = lat["student_onnx_cpu_ms"]["4_threads"][r_key]
        c1 = lat["student_onnx_cpu_ms"]["1_threads"][r_key]
        lines.append(f"| {r_key} | {gflops:.3f} | {sgpu:.3f} | {t_str} | {sp_str} | {c4:.2f} | {c1:.2f} |")

    lines += [
        "",
        "## 5. ONNX Numerical Parity (PyTorch vs ONNXRuntime)",
        "",
        "| Resolution | Max Depth Diff (m) | Max Mask Diff |",
        "|---|---:|---:|",
    ]
    for r_key, pm in results["onnx"]["dynamic"]["parity"].items():
        lines.append(f"| {r_key} | `{pm['max_diff_depth']:.6f}` | `{pm['max_diff_mask']:.6f}` |")

    lines += [
        "",
        "## 6. Visual Comparisons",
        "",
        "See `results/vis_compare_0.png` and `results/vis_compare_1.png` (`RGB | MoGe-2 | Student | AbsRel Error`).",
        "",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=f"{CHECKPOINT_DIR}/best_overall.pt")
    parser.add_argument("--raw_dir", type=str, default=RAW_COCO_NVME)
    parser.add_argument("--cache_dir", type=str, default=CACHE_NVME)
    parser.add_argument("--weights", type=str, default=TEACHER_WEIGHTS)
    parser.add_argument("--export_dir", type=str, default=EXPORT_DIR)
    parser.add_argument("--results_dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--stress_n", type=int, default=400)
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    export_dir = ensure_dir(args.export_dir)
    results_dir = ensure_dir(args.results_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1) Load checkpoint & convert to deploy mode
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    train_model = MobileMetricDepthNet(pretrained=False, deploy_mode=False)
    train_model.load_state_dict(ckpt["model"], strict=True)
    deploy_model = train_model.to_deploy()

    train_params_m = count_params_m(train_model)
    deploy_params_m = count_params_m(deploy_model)
    deploy_pt_path = Path(CHECKPOINT_DIR) / "student_deploy.pt"
    ensure_dir(CHECKPOINT_DIR)
    torch.save(deploy_model.state_dict(), deploy_pt_path)
    print(f"[EXPORT] train={train_params_m:.3f}M | deploy={deploy_params_m:.3f}M | saved {deploy_pt_path}", flush=True)

    # 2) Export ONNX & verify parity
    onnx_info = export_onnx_models(deploy_model, export_dir)
    print(f"[ONNX] Exported dynamic ({onnx_info['dynamic']['size_mb']:.2f} MB) + static models.", flush=True)
    for r_key, pm in onnx_info["dynamic"]["parity"].items():
        print(f"  parity {r_key}: max_diff_depth={pm['max_diff_depth']:.6f}, max_diff_mask={pm['max_diff_mask']:.6f}", flush=True)

    if args.smoke_test:
        # Quick smoke latency check without full teacher eval
        lat = benchmark_latency(deploy_model, None, Path(onnx_info["dynamic"]["path"]), device)
        print("[SMOKE EVAL] Student GFLOPs:", lat["student_gflops"], flush=True)
        print("[SMOKE EVAL] Student GPU FP16 (ms):", lat["student_gpu_ms"], flush=True)
        return

    # 3) Load original MoGe-2 Teacher for direct raw-image benchmark
    from moge.model.v2 import MoGeModel

    teacher = MoGeModel.from_pretrained(args.weights).to(device).eval()
    teacher_params_m = count_params_m(teacher)
    print(f"[EVAL] Loaded MoGe-2 teacher ({teacher_params_m:.2f}M params) on {device}", flush=True)

    meta = np.load(Path(args.cache_dir) / "meta.npz", allow_pickle=False)
    val_indices = meta["val_indices"]
    filenames = meta["filenames"]
    buckets = meta["bucket"]
    raw_dir = Path(args.raw_dir)

    deploy_gpu = deploy_model.to(device).eval()

    # 4) Primary evaluation: fresh raw COCO val images vs fresh MoGe-2 inference
    print(f"[EVAL] Running primary native-aspect benchmark on {len(val_indices)} val images ...", flush=True)
    per_img_all = []
    per_img_bucket = {0: [], 1: [], 2: []}
    mi_all = mu_all = 0
    mi_b = {0: 0, 1: 0, 2: 0}
    mu_b = {0: 0, 1: 0, 2: 0}
    vis_pool = []

    # Stratified subset for multi-res stress test
    rng = np.random.default_rng(42)
    stress_indices = []
    for b_id in (0, 1, 2):
        b_vals = val_indices[buckets[val_indices] == b_id]
        k = max(1, int(round(args.stress_n * len(b_vals) / max(1, len(val_indices)))))
        k = min(k, len(b_vals))
        stress_indices.extend(rng.choice(b_vals, size=k, replace=False).tolist())
    stress_set = set(stress_indices)
    stress_gt_cache = {}  # idx -> (rgb_np, gt_d_np, valid_np)

    t0 = time.time()
    with torch.inference_mode():
        for step, idx in enumerate(val_indices):
            fname = str(filenames[idx])
            b_id = int(buckets[idx])
            bgr = cv2.imread(str(raw_dir / fname), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            oh, ow = rgb.shape[:2]

            # Teacher inference on fresh original image
            img_t = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0
            tout = teacher.infer(img_t, num_tokens=TEACHER_NUM_TOKENS, apply_mask=False, force_projection=True, use_fp16=True)
            gt_d = tout["depth"].float().cpu().numpy()
            gt_m = tout["mask"].bool().cpu().numpy() if "mask" in tout else np.ones_like(gt_d, dtype=bool)
            valid = gt_m & np.isfinite(gt_d) & (gt_d > D_MIN) & (gt_d < D_MAX)
            if valid.mean() < 0.05:
                continue

            # Student inference at native aspect ratio (max side 384, mult of 16)
            sh, sw = compute_native_hw(oh, ow, max_side=CACHE_MAX_SIDE)
            rgb_s = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
            s_in = torch.from_numpy(rgb_s).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p_d, p_m = deploy_gpu(s_in)
            p_d = F.interpolate(p_d.float(), size=(oh, ow), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
            p_m = (F.interpolate(p_m.float(), size=(oh, ow), mode="bilinear", align_corners=False).squeeze().cpu().numpy() > 0.5)

            m = compute_metrics_arrays(p_d, gt_d, valid)
            if not m:
                continue
            per_img_all.append(m)
            per_img_bucket[b_id].append(m)
            inter = int((p_m & valid).sum())
            union = int((p_m | valid).sum())
            mi_all += inter
            mu_all += union
            mi_b[b_id] += inter
            mu_b[b_id] += union

            if len(vis_pool) < 12 and step % max(1, len(val_indices) // 12) == 0:
                vis_pool.append({"name": fname, "rgb": rgb, "gt_d": gt_d, "pred_d": p_d, "valid": valid, "h": sh, "w": sw, "abs_rel": m["abs_rel"]})

            if idx in stress_set:
                # Cache GT in memory briefly (400 imgs * ~0.5MB = ~200MB RAM!)
                stress_gt_cache[idx] = (rgb, gt_d.astype(np.float16), valid)

            if (step + 1) % 250 == 0 or (step + 1) == len(val_indices):
                print(f"  [PRIMARY] {step+1}/{len(val_indices)} ({time.time()-t0:.1f}s)", flush=True)

    primary_eval = aggregate_metrics(per_img_all, mi_all, mu_all)
    primary_by_bucket = {
        BUCKET_NAMES[b]: aggregate_metrics(per_img_bucket[b], mi_b[b], mu_b[b])
        for b in (0, 1, 2)
        if len(per_img_bucket[b]) > 0
    }
    print(
        f"[PRIMARY DONE] AbsRel={primary_eval['abs_rel']:.4f} | d1={primary_eval['d1']*100:.2f}% | "
        f"AbsRel(rel)={primary_eval['abs_rel_rel']:.4f} | d1(rel)={primary_eval['d1_rel']*100:.2f}% | "
        f"MaskIoU={primary_eval['mask_iou']*100:.2f}%",
        flush=True,
    )

    # Save visual grids (2 grids of 6 images each)
    if len(vis_pool) >= 6:
        save_visual_grid(vis_pool[:6], results_dir / "vis_compare_0.png")
    if len(vis_pool) >= 12:
        save_visual_grid(vis_pool[6:12], results_dir / "vis_compare_1.png")

    # 5) Multi-resolution stress test on 400 stratified val images
    print(f"[EVAL] Running 7-resolution stress test on {len(stress_gt_cache)} images ...", flush=True)
    multi_eval = {}
    with torch.inference_mode():
        for (rh, rw) in STRESS_TEST_RESOLUTIONS:
            p_list = []
            mi = mu = 0
            for idx, (rgb, gt_d_f16, valid) in stress_gt_cache.items():
                oh, ow = rgb.shape[:2]
                gt_d = gt_d_f16.astype(np.float32)
                rgb_s = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if rh < oh else cv2.INTER_LINEAR)
                s_in = torch.from_numpy(rgb_s).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p_d, p_m = deploy_gpu(s_in)
                p_d = F.interpolate(p_d.float(), size=(oh, ow), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
                p_m = (F.interpolate(p_m.float(), size=(oh, ow), mode="bilinear", align_corners=False).squeeze().cpu().numpy() > 0.5)
                m = compute_metrics_arrays(p_d, gt_d, valid)
                if m:
                    p_list.append(m)
                    mi += int((p_m & valid).sum())
                    mu += int((p_m | valid).sum())
            rm = aggregate_metrics(p_list, mi, mu)
            multi_eval[f"{rh}x{rw}"] = rm
            print(
                f"  [RES {rh}x{rw}] AbsRel={rm['abs_rel']:.4f} | d1={rm['d1']*100:.2f}% | "
                f"AbsRel(rel)={rm['abs_rel_rel']:.4f} | d1(rel)={rm['d1_rel']*100:.2f}% | MaskIoU={rm['mask_iou']*100:.2f}%",
                flush=True,
            )

    stress_gt_cache.clear()

    # 6) Latency & Efficiency benchmark
    print("[EVAL] Running latency & FLOPs benchmarks ...", flush=True)
    lat = benchmark_latency(deploy_model, teacher, Path(onnx_info["dynamic"]["path"]), device)

    results = {
        "model_info": {
            "teacher_params_m": round(teacher_params_m, 2),
            "student_train_params_m": round(train_params_m, 3),
            "student_deploy_params_m": round(deploy_params_m, 3),
            "param_reduction_x": round(teacher_params_m / deploy_params_m, 1),
            "checkpoint": args.ckpt,
            "best_stage": ckpt.get("stage", "unknown"),
            "best_epoch": ckpt.get("epoch", -1),
            "best_tag": ckpt.get("tag", "unknown"),
        },
        "primary_native_eval": primary_eval,
        "primary_by_bucket": primary_by_bucket,
        "multi_res_stress_eval": multi_eval,
        "latency_and_efficiency": lat,
        "onnx": onnx_info,
    }

    with open(results_dir / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    write_markdown_report(results, results_dir / "REPORT.md")
    print(f"[DONE] Saved report to {results_dir / 'REPORT.md'} and {results_dir / 'eval_results.json'}", flush=True)


if __name__ == "__main__":
    main()
