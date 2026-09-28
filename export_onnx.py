"""
export_onnx.py
OPTIMIZATION STAGE 2: ONNX Graph Export and Compilation

This module exports the PyTorch computational graphs of the editing pipeline 
into static ONNX formats, enabling highly optimized CPU inference via ONNX Runtime.

Architectural Decisions:
    1. Static Input Shapes: Grounding DINO and SAM 2 utilize dynamic Python-side 
       shape logic (e.g., deformable attention) that cannot be traced to static C++ 
       graphs dynamically. Forcing fixed resolutions enables aggressive constant folding.
    2. Partial SAM 2 Export: Only the heavy Hiera vision encoder is exported. 
       The prompt encoder and mask decoder remain in PyTorch due to their negligible 
       latency and requirement for dynamic coordinate inputs.
    3. Pre-fused LoRA: The Latent Consistency Model (LCM) LoRA is fused directly 
       into the U-Net weights in PyTorch prior to export, completely eliminating 
       LoRA adapter overhead in the compiled ONNX graph.
    4. Graph Optimization: ORT is configured to Level EXTENDED (ORT_ENABLE_EXTENDED) 
       to apply hardware-agnostic optimizations (e.g., Node Fusion, Constant Folding) 
       and serialize the optimized graph to disk for zero-overhead loading in future runs.
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import onnxruntime as ort

# Global dictionary to log benchmark metrics for the final project report
REPORT = {} 


# ---------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------

def get_dir_size_mb(path):
    """Calculates the total storage footprint (MB) of a directory or file.
    Required because ONNX models >2GB split weights into external binary files."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size / 1e6
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def get_parameter_count_m(module):
    """Calculates model parameters in millions."""
    return sum(p.numel() for p in module.parameters()) / 1e6


def export_to_onnx(module, args, path, input_names, output_names, opset):
    """Wraps torch.onnx.export, explicitly disabling the experimental Dynamo backend
    to ensure stable tracing of complex vision architectures."""
    kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        do_constant_folding=True, 
    )
    with torch.no_grad():
        try:
            torch.onnx.export(module, args, str(path), dynamo=False, **kwargs)
        except TypeError: 
            torch.onnx.export(module, args, str(path), **kwargs)


def create_ort_session(path, threads, level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL, save_to=None):
    """Instantiates an ONNX Runtime InferenceSession with specified threading and optimization flags."""
    so = ort.SessionOptions()
    so.graph_optimization_level = level
    so.intra_op_num_threads = threads
    if save_to:
        so.optimized_model_filepath = str(save_to)
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def compile_optimized_graph(onnx_path, threads):
    """Generates and serializes a hardware-optimized ONNX graph."""
    opt_path = Path(str(onnx_path).replace(".onnx", "_opt.onnx"))
    create_ort_session(onnx_path, threads, ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, save_to=opt_path)
    return opt_path


def benchmark_execution(fn, warmup=1, runs=3):
    """Records average wall-clock execution time, discarding initial warm-up anomalies."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t = time.time()
        fn()
        times.append(time.time() - t)
    return float(np.mean(times))


def verify_numerical_parity(name, torch_outs, ort_outs):
    """Validates structural integrity by checking maximum absolute deviation between PyTorch and ONNX tensors."""
    diffs = []
    for i, (a, b) in enumerate(zip(torch_outs, ort_outs)):
        d = float(np.abs(a - b).max())
        diffs.append(d)
        print(f"   [{name}] Output {i} Maximum Deviation: {d:.2e}")
    return diffs


# ---------------------------------------------------------------
# Stage 1: Grounding DINO Export
# ---------------------------------------------------------------

class DinoWrapper(nn.Module):
    """Encapsulates Grounding DINO to bypass complex dictionary outputs and 
    dynamically instantiate the pixel mask inside the static computational graph."""
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, input_ids, token_type_ids, attention_mask, pixel_values):
        b, _, h, w = pixel_values.shape
        pixel_mask = torch.ones((b, h, w), dtype=torch.long, device=pixel_values.device)
        out = self.m(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
        )
        return out.logits, out.pred_boxes


def preprocess_dino_static(image, processor, size):
    """Forces images into a static tensor dimension required for ONNX tracing."""
    ip = processor.image_processor
    arr = np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    arr = (arr - np.array(ip.image_mean, dtype=np.float32)) / np.array(ip.image_std, dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def tokenize_dino_static(text, processor, text_len):
    """Forces text prompts into a static token length via zero-padding."""
    text = text.lower().strip()
    if not text.endswith("."):
        text += "."
    return processor.tokenizer(text, padding="max_length", max_length=text_len,
                               truncation=True, return_tensors="pt")


def export_dino(out_dir, opset, size, text_len, threads, verify):
    print("\n=== [Stage 1] Exporting Grounding DINO ===")
    from grounding import load_model

    processor, model, _ = load_model()
    model = model.to("cpu").eval()
    wrapper = DinoWrapper(model).eval()

    dummy_img = Image.fromarray(np.random.randint(0, 255, (size, size, 3), dtype=np.uint8))
    pixel_values = preprocess_dino_static(dummy_img, processor, size)
    tok = tokenize_dino_static("a car.", processor, text_len)
    args = (tok.input_ids, tok.token_type_ids, tok.attention_mask, pixel_values)

    stage_dir = Path(out_dir) / "dino"
    stage_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = stage_dir / "grounding_dino.onnx"

    t = time.time()
    export_to_onnx(
        wrapper, args, onnx_path,
        input_names=["input_ids", "token_type_ids", "attention_mask", "pixel_values"],
        output_names=["logits", "pred_boxes"],
        opset=opset,
    )
    export_s = time.time() - t
    opt_path = compile_optimized_graph(onnx_path, threads)

    info = {
        "params_M": round(get_parameter_count_m(model), 1),
        "input_size": size, "text_len": text_len, "opset": opset,
        "export_seconds": round(export_s, 1),
        "onnx_fp32_MB": round(get_dir_size_mb(onnx_path), 1),
        "onnx_optimized_MB": round(get_dir_size_mb(opt_path), 1),
    }

    if verify:
        feeds = {k: v.numpy() for k, v in zip(["input_ids", "token_type_ids", "attention_mask", "pixel_values"], args)}
        sess = create_ort_session(opt_path, threads)
        ort_outs = sess.run(None, feeds)
        with torch.no_grad():
            torch_outs = [o.numpy() for o in wrapper(*args)]
        info["max_abs_diff"] = verify_numerical_parity("DINO", torch_outs, ort_outs)
        info["torch_sec"] = round(benchmark_execution(lambda: wrapper(*args)), 2)
        info["ort_sec"] = round(benchmark_execution(lambda: sess.run(None, feeds)), 2)
        print(f"   Latency Comparison | PyTorch: {info['torch_sec']}s -> ORT: {info['ort_sec']}s")

    REPORT["dino"] = info
    del model, wrapper
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


# ---------------------------------------------------------------
# Stage 2: SAM 2 Image Encoder Export
# ---------------------------------------------------------------

class Sam2EncoderWrapper(nn.Module):
    """Isolates the SAM 2 Hiera vision encoder. Yields the deep image embeddings 
    required by the lightweight mask decoder."""
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, pixel_values):
        feats = self.m.get_image_embeddings(pixel_values)
        return tuple(feats)


def export_sam2(out_dir, opset, threads, verify):
    print("\n=== [Stage 2] Exporting SAM 2 Vision Encoder ===")
    from sam2 import load_sam2

    processor, model = load_sam2("cpu")
    model = model.to("cpu").eval()
    wrapper = Sam2EncoderWrapper(model).eval()

    pixel_values = torch.randn(1, 3, 1024, 1024) 
    with torch.no_grad():
        n_out = len(wrapper(pixel_values))

    stage_dir = Path(out_dir) / "sam2"
    stage_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = stage_dir / "sam2_image_encoder.onnx"

    t = time.time()
    export_to_onnx(
        wrapper, (pixel_values,), onnx_path,
        input_names=["pixel_values"],
        output_names=[f"embedding_{i}" for i in range(n_out)],
        opset=opset,
    )
    export_s = time.time() - t
    opt_path = compile_optimized_graph(onnx_path, threads)

    info = {
        "params_M_full_model": round(get_parameter_count_m(model), 1),
        "params_M_encoder": round(get_parameter_count_m(model.vision_encoder) if hasattr(model, "vision_encoder") else float("nan"), 1),
        "opset": opset,
        "export_seconds": round(export_s, 1),
        "onnx_fp32_MB": round(get_dir_size_mb(onnx_path), 1),
        "onnx_optimized_MB": round(get_dir_size_mb(opt_path), 1),
    }

    if verify:
        sess = create_ort_session(opt_path, threads)
        feeds = {"pixel_values": pixel_values.numpy()}
        ort_outs = sess.run(None, feeds)
        with torch.no_grad():
            torch_outs = [o.numpy() for o in wrapper(pixel_values)]
        info["max_abs_diff"] = verify_numerical_parity("SAM2", torch_outs, ort_outs)
        info["torch_sec"] = round(benchmark_execution(lambda: wrapper(pixel_values)), 2)
        info["ort_sec"] = round(benchmark_execution(lambda: sess.run(None, feeds)), 2)
        print(f"   Latency Comparison | PyTorch: {info['torch_sec']}s -> ORT: {info['ort_sec']}s")

    REPORT["sam2"] = info
    del model, wrapper
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


# ---------------------------------------------------------------
# Stage 3: Stable Diffusion + LCM-LoRA Export
# ---------------------------------------------------------------

def export_sd(out_dir, threads, verify):
    print("\n=== [Stage 3] Exporting LCM-Fused Stable Diffusion ===")
    from optimum.onnxruntime import ORTStableDiffusionInpaintPipeline
    from replace_lcm import load_lcm_inpainter

    stage_dir = Path(out_dir) / "sd_lcm"
    pt_dir = stage_dir / "fused_pytorch"
    onnx_dir = stage_dir / "onnx"
    stage_dir.mkdir(parents=True, exist_ok=True)

    print("   Fusing LCM parameters into PyTorch Base Weights...")
    pipe = load_lcm_inpainter("cpu", fuse_lora=True)
    pipe.save_pretrained(str(pt_dir))

    info = {
        "unet_params_M": round(get_parameter_count_m(pipe.unet), 1),
        "text_encoder_params_M": round(get_parameter_count_m(pipe.text_encoder), 1),
        "vae_params_M": round(get_parameter_count_m(pipe.vae), 1),
        "pytorch_fp32_MB": round(get_dir_size_mb(pt_dir), 1),
    }

    print("   Compiling Sub-Graphs via Optimum Toolkit...")
    t = time.time()
    ort_pipe = ORTStableDiffusionInpaintPipeline.from_pretrained(
        str(pt_dir), export=True, provider="CPUExecutionProvider")
    ort_pipe.save_pretrained(str(onnx_dir))
    
    info["export_seconds"] = round(time.time() - t, 1)
    info["onnx_fp32_MB"] = round(get_dir_size_mb(onnx_dir), 1)

    if verify:
        img = Image.new("RGB", (512, 512), (120, 160, 90))
        mask = Image.new("L", (512, 512), 0)
        mask.paste(255, (192, 192, 320, 320))
        common = dict(prompt="empty background, natural scene", image=img, mask_image=mask,
                      height=512, width=512, num_inference_steps=4, guidance_scale=1.5)

        info["ort_sec_4steps"] = round(benchmark_execution(
            lambda: ort_pipe(generator=np.random.RandomState(42), **common), warmup=1, runs=2), 2)
        info["torch_sec_4steps"] = round(benchmark_execution(
            lambda: pipe(generator=torch.Generator("cpu").manual_seed(42), **common), warmup=1, runs=2), 2)
        print(f"   Latency Comparison | PyTorch: {info['torch_sec_4steps']}s -> ORT: {info['ort_sec_4steps']}s (4 Steps)")

    REPORT["sd_lcm"] = info
    del pipe, ort_pipe
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()


# ---------------------------------------------------------------
# Execution Entry Point
# ---------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export multimodal editing pipeline to ONNX format.")
    parser.add_argument("--stages", nargs="+", default=["dino", "sam2", "sd"], choices=["dino", "sam2", "sd"])
    parser.add_argument("--out", default="onnx_models")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dino-size", type=int, default=800)
    parser.add_argument("--text-len", type=int, default=32)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    verify = not args.skip_verify
    Path(args.out).mkdir(parents=True, exist_ok=True)
    
    print(f"Environment: ONNX Runtime v{ort.__version__} | PyTorch v{torch.__version__} | Active Threads: {args.threads}")

    stages = {
        "dino": lambda: export_dino(args.out, args.opset, args.dino_size, args.text_len, args.threads, verify),
        "sam2": lambda: export_sam2(args.out, args.opset, args.threads, verify),
        "sd": lambda: export_sd(args.out, args.threads, verify),
    }
    
    for name in args.stages:
        try:
            stages[name]()
        except Exception as e: 
            print(f"   [!] Stage '{name}' Export Failed: {type(e).__name__}: {e}")
            REPORT[name] = {"error": f"{type(e).__name__}: {e}"}

    REPORT["env"] = {"onnxruntime": ort.__version__, "torch": torch.__version__, "threads": args.threads}
    report_path = Path(args.out) / "export_report.json"
    report_path.write_text(json.dumps(REPORT, indent=2))
    print(f"\n[Success] Architectural metrics and latency benchmarks serialized to: {report_path}")