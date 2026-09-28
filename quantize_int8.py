"""
quantize_int8.py
OPTIMIZATION STAGE 3: INT8 Dynamic Quantization

This module applies dynamic INT8 quantization to the exported ONNX graphs. 
Weights are compressed to 8-bit integers offline, while activations are 
quantized dynamically during inference.

Architectural Decisions:
  1. Operator Targeting: Only MatMul nodes (Attention projections, FF layers) 
     are quantized. Convolutions remain in FP32 due to poor CPU INT8 Conv support.
  2. Precision Preservation: Critical topological nodes are excluded from quantization 
     to prevent catastrophic accuracy degradation:
       - DINO: Bounding box regression MLP, class heads, deformable attention offsets.
       - U-Net: Time embeddings (critical for diffusion schedule tracking).
       - VAE: Excluded entirely to prevent severe color banding in pixel space.
  3. Verification: Quantized graphs are mathematically verified against FP32 baselines 
     using PSNR (Peak Signal-to-Noise Ratio), IoU (Intersection over Union), 
     and Cosine Similarity.
"""

import argparse
import gc
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from export_onnx import benchmark_execution as bench, get_dir_size_mb, create_ort_session, preprocess_dino_static, tokenize_dino_static
REPORT = {}

DINO_EXCLUDE = ["bbox_embed", "class_embed", "sampling_offsets", "attention_weights", "reference_points"]
SAM2_EXCLUDE = []
UNET_EXCLUDE = ["time_embedding", "add_embedding"]


# ---------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------

def find_nodes(model_path, substrings):
    if not substrings:
        return []
    m = onnx.load(str(model_path), load_external_data=False)
    return [n.name for n in m.graph.node if any(s in n.name for s in substrings)]


def op_summary(model_path):
    m = onnx.load(str(model_path), load_external_data=False)
    c = Counter(n.op_type for n in m.graph.node)
    keys = ["MatMul", "MatMulInteger", "Gemm", "Conv", "ConvInteger",
            "DynamicQuantizeLinear", "QuantizeLinear", "DequantizeLinear"]
    return {k: c[k] for k in keys if c.get(k)}


def prep(src, tmp_dir, external):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = tmp_dir / "model_pre.onnx"
    try:
        quant_pre_process(str(src), str(out), skip_symbolic_shape=True,
                          save_as_external_data=external, all_tensors_to_one_file=external)
        return out
    except Exception as e:
        print(f"   [!] Pre-process skipped: {type(e).__name__}: {e}")
        return Path(src)


class ListReader(CalibrationDataReader):
    def __init__(self, feeds):
        self._it = iter(feeds)
    def get_next(self):
        return next(self._it, None)


def quantize_model(src, dst, exclude, args, external=False, calib_feeds=None):
    dst = Path(dst)
    tmp_dir = dst.parent / "_tmp_pre"
    pre = prep(src, tmp_dir, external)
    t = time.time()
    try:
        if args.mode == "static" and calib_feeds is not None:
            quantize_static(
                str(pre), str(dst), ListReader(calib_feeds),
                quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                nodes_to_exclude=exclude, calibrate_method=CalibrationMethod.MinMax,
            )
        else:
            kwargs = dict(
                op_types_to_quantize=["MatMul"], per_channel=args.per_channel,
                reduce_range=args.reduce_range, weight_type=QuantType.QInt8,
                nodes_to_exclude=exclude,
            )
            try:
                quantize_dynamic(str(pre), str(dst), use_external_data_format=external, **kwargs)
            except TypeError:
                quantize_dynamic(str(pre), str(dst), **kwargs)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True) 
    return time.time() - t


def cosine(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def box_iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / (union + 1e-9))


def cxcywh_to_xyxy(b):
    cx, cy, w, h = b
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def load_images(folder, n):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in exts)[:n]
    return [Image.open(p).convert("RGB") for p in files]


def get_test_image(args):
    if args.test_image:
        return Image.open(args.test_image).convert("RGB")
    if args.calib_dir:
        imgs = load_images(args.calib_dir, 1)
        if imgs: return imgs[0]
    print("   [!] WARNING: No --test-image provided, generating procedural noise.")
    return Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8))


def load_prev_report(out_dir):
    p = Path(out_dir) / "export_report.json"
    return json.loads(p.read_text()) if p.exists() else {}


def finish(name, info, fp32_path, int8_path):
    info["fp32_MB"] = round(get_dir_size_mb(fp32_path), 1)
    info["int8_MB"] = round(get_dir_size_mb(int8_path), 1)
    info["compression_x"] = round(info["fp32_MB"] / max(info["int8_MB"], 1e-6), 2)
    if "fp32_sec" in info and "int8_sec" in info:
        info["speedup_x"] = round(info["fp32_sec"] / max(info["int8_sec"], 1e-6), 2)
    REPORT[name] = info
    print("   ", info)


# ---------------------------------------------------------------
# Stage 1: Grounding DINO
# ---------------------------------------------------------------

def quant_dino(args, prev):
    print("\n=== [Stage 1] Grounding DINO INT8 Quantization ===")
    from transformers import AutoProcessor
    from grounding import MODEL_NAME

    size = prev.get("dino", {}).get("input_size", args.dino_size)
    text_len = prev.get("dino", {}).get("text_len", args.text_len)
    src = Path(args.out) / "dino" / "grounding_dino.onnx"
    if not src.exists(): raise FileNotFoundError(f"{src} not found.")

    dst_dir = Path(args.out) / "dino_int8"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"grounding_dino_int8_{args.mode}.onnx"
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    exclude = find_nodes(src, DINO_EXCLUDE)
    print(f"   Excluding {len(exclude)} precision-critical nodes")
    secs = quantize_model(src, dst, exclude, args)
    
    info = {"mode": args.mode, "quantize_seconds": round(secs, 1), 
            "excluded_nodes": len(exclude), "ops_fp32": op_summary(src), "ops_int8": op_summary(dst)}

    if not args.skip_verify:
        img = get_test_image(args)
        tok = tokenize_dino_static(args.prompt, processor, text_len)
        feeds = {
            "input_ids": tok.input_ids.numpy(),
            "token_type_ids": tok.token_type_ids.numpy(),
            "attention_mask": tok.attention_mask.numpy(),
            "pixel_values": preprocess_dino_static(img, processor, size).numpy(),
        }
        s32, s8 = create_ort_session(src, args.threads), create_ort_session(dst, args.threads)
        o32, o8 = s32.run(None, feeds), s8.run(None, feeds)

        def top(outs):
            logits = np.clip(outs[0][0], -50, 50)
            scores = (1 / (1 + np.exp(-logits))).max(-1)
            i = int(scores.argmax())
            return scores, i, outs[1][0][i]

        sc32, i32, b32 = top(o32)
        sc8, i8, b8 = top(o8)
        info["top1_box_iou"] = round(box_iou_xyxy(cxcywh_to_xyxy(b32), cxcywh_to_xyxy(b8)), 4)
        info["fp32_sec"] = round(bench(lambda: s32.run(None, feeds)), 2)
        info["int8_sec"] = round(bench(lambda: s8.run(None, feeds)), 2)
        print(f"   Latency | FP32: {info['fp32_sec']}s -> INT8: {info['int8_sec']}s (Top-1 IoU: {info['top1_box_iou']})")
    
    finish("dino", info, src, dst)


# ---------------------------------------------------------------
# Stage 2: SAM 2 Image Encoder
# ---------------------------------------------------------------

def preprocess_sam2(image):
    arr = np.asarray(image.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    arr = (arr - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return arr.transpose(2, 0, 1)[None].astype(np.float32)


def quant_sam2(args, prev):
    print("\n=== [Stage 2] SAM 2 Vision Encoder INT8 Quantization ===")
    src = Path(args.out) / "sam2" / "sam2_image_encoder.onnx"
    if not src.exists(): raise FileNotFoundError(f"{src} not found.")

    dst_dir = Path(args.out) / "sam2_int8"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"sam2_image_encoder_int8_{args.mode}.onnx"

    exclude = find_nodes(src, SAM2_EXCLUDE)
    secs = quantize_model(src, dst, exclude, args)
    
    info = {"mode": args.mode, "quantize_seconds": round(secs, 1),
            "ops_fp32": op_summary(src), "ops_int8": op_summary(dst)}

    if not args.skip_verify:
        feeds = {"pixel_values": preprocess_sam2(get_test_image(args))}
        s32, s8 = create_ort_session(src, args.threads), create_ort_session(dst, args.threads)
        o32, o8 = s32.run(None, feeds), s8.run(None, feeds)
        info["embedding_cosine"] = [round(cosine(a, b), 5) for a, b in zip(o32, o8)]
        info["fp32_sec"] = round(bench(lambda: s32.run(None, feeds)), 2)
        info["int8_sec"] = round(bench(lambda: s8.run(None, feeds)), 2)
        print(f"   Latency | FP32: {info['fp32_sec']}s -> INT8: {info['int8_sec']}s (Cosine Sim: {info['embedding_cosine']})")
    
    finish("sam2", info, src, dst)


# ---------------------------------------------------------------
# Stage 3: Stable Diffusion
# ---------------------------------------------------------------

def copy_small_files(src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.is_file() and f.suffix in (".json", ".txt"):
            shutil.copy2(f, dst_dir / f.name)


def run_sd(model_dir, img, mask, threads):
    from optimum.onnxruntime import ORTStableDiffusionInpaintPipeline
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    pipe = ORTStableDiffusionInpaintPipeline.from_pretrained(str(model_dir), provider="CPUExecutionProvider", session_options=so)
    common = dict(prompt="empty background, natural scene, seamless", image=img, mask_image=mask, height=512, width=512, num_inference_steps=4, guidance_scale=1.5)
    
    out = pipe(**common).images[0] 
    sec = bench(lambda: pipe(**common), warmup=0, runs=2)
    
    del pipe
    gc.collect()
    return out, sec


def quant_sd(args, prev):
    print("\n=== [Stage 3] Stable Diffusion INT8 Quantization ===")
    fp32_dir = Path(args.out) / "sd_lcm" / "onnx"
    int8_dir = Path(args.out) / "sd_lcm" / "onnx_int8"
    if not fp32_dir.exists(): raise FileNotFoundError(f"{fp32_dir} not found.")
    if int8_dir.exists(): shutil.rmtree(int8_dir)

    shutil.copytree(fp32_dir, int8_dir, ignore=shutil.ignore_patterns(*args.sd_components))

    info = {"mode": "dynamic", "components_quantized": args.sd_components, "components": {}}
    total_secs = 0.0
    
    for comp in args.sd_components:
        comp_src = fp32_dir / comp
        model_src = comp_src / "model.onnx"
        if not model_src.exists(): model_src = sorted(comp_src.glob("*.onnx"))[0]
        comp_dst = int8_dir / comp
        copy_small_files(comp_src, comp_dst)
        external = get_dir_size_mb(comp_src) > 1800 
        exclude = find_nodes(model_src, UNET_EXCLUDE if comp == "unet" else [])
        
        print(f"   Quantizing {comp.upper()}...")
        secs = quantize_model(model_src, comp_dst / "model.onnx", exclude, args, external=external)
        total_secs += secs
        
        info["components"][comp] = {
            "fp32_MB": round(get_dir_size_mb(comp_src), 1),
            "int8_MB": round(get_dir_size_mb(comp_dst), 1),
        }
        print(f"   {comp.upper()} Compression: {info['components'][comp]['fp32_MB']} MB -> {info['components'][comp]['int8_MB']} MB")
        
    info["quantize_seconds"] = round(total_secs, 1)

    if not args.skip_verify:
        img = get_test_image(args).resize((512, 512))
        mask = Image.new("L", (512, 512), 0)
        mask.paste(255, (192, 192, 320, 320))
        
        print("   Benchmarking FP32...")
        out32, info["fp32_sec"] = run_sd(fp32_dir, img, mask, args.threads)
        print("   Benchmarking INT8...")
        out8, info["int8_sec"] = run_sd(int8_dir, img, mask, args.threads)
        
        info["psnr_int8_vs_fp32_dB"] = round(psnr(np.array(out32), np.array(out8)), 2)
        out32.save(Path(args.out) / "sd_fp32_sample.png")
        out8.save(Path(args.out) / "sd_int8_sample.png")
        print(f"   Latency | FP32: {info['fp32_sec']}s -> INT8: {info['int8_sec']}s (PSNR: {info['psnr_int8_vs_fp32_dB']} dB)")
        
    finish("sd_lcm", info, fp32_dir, int8_dir)


def print_summary():
    print("\n================ INT8 COMPRESSION SUMMARY ================")
    print(f"{'Module':12s} | {'FP32 (MB)':>10s} | {'INT8 (MB)':>10s} | {'Compression':>12s} | {'FP32 (s)':>10s} | {'INT8 (s)':>10s}")
    print("-" * 75)
    for name, i in REPORT.items():
        if "error" in i: continue
        print(f"{name.upper():12s} | {i.get('fp32_MB', '-'):>10} | {i.get('int8_MB', '-'):>10} | {i.get('compression_x', '-'):>11}x | {i.get('fp32_sec', '-'):>10} | {i.get('int8_sec', '-'):>10}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="+", default=["dino", "sam2", "sd"], choices=["dino", "sam2", "sd"])
    parser.add_argument("--out", default="onnx_models")
    parser.add_argument("--mode", default="dynamic", choices=["dynamic", "static"])
    parser.add_argument("--calib-dir", default=None)
    parser.add_argument("--calib-n", type=int, default=16)
    parser.add_argument("--test-image", default=None)
    parser.add_argument("--prompt", default="a car.")
    parser.add_argument("--sd-components", nargs="+", default=["unet", "text_encoder"], choices=["unet", "text_encoder"])
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--reduce-range", action="store_true")
    parser.add_argument("--dino-size", type=int, default=800)
    parser.add_argument("--text-len", type=int, default=32)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    prev = load_prev_report(args.out)

    stages = {"dino": quant_dino, "sam2": quant_sam2, "sd": quant_sd}
    for name in args.stages:
        try:
            stages[name](args, prev)
        except Exception as e:
            print(f"   [!] Stage '{name}' failed: {type(e).__name__}: {e}")

    REPORT["env"] = {"onnxruntime": ort.__version__, "mode": args.mode, "threads": args.threads}
    path = Path(args.out) / "int8_report.json"
    path.write_text(json.dumps(REPORT, indent=2))
    print_summary()