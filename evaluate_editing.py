# evaluate_editing.py
# This script answers the REAL question this whole project is graded on:
# "How fast/heavy is this pipeline when it MUST run on CPU only?"
# Everything before this point (GPU prototyping) was just for building and
# debugging quickly. This script forces CPU, times each stage separately,
# and reports model sizes - exactly what the problem statement asks for.

import time
import os
import json
import argparse
import psutil  # lets us measure RAM usage, not just time.\push
import torch
from PIL import Image

# Reusing our existing pipeline pieces - nothing new is being built here,
# we are just wrapping them with timing/measurement code.
from grounding import load_model as load_dino, detect_objects
from sam2 import load_sam2, get_mask_from_box
from inpaint_diffusion import load_diffusion_inpainter, remove_object_diffusion

DEVICE = "cpu"  # <-- hardcoded on purpose. This script is ONLY for CPU testing.


def get_model_size_mb(model):
    """
    Calculates how much disk space a PyTorch model's weights would take up,
    based on parameter count and their data type (float32 = 4 bytes each).
    This is an approximation of on-disk checkpoint size, not exact, but
    close enough for comparison purposes.
    """
    total_params = sum(p.numel() for p in model.parameters())
    # Assuming float32 (4 bytes per parameter) since we run CPU in fp32
    size_mb = (total_params * 4) / (1024 ** 2)
    return total_params, size_mb


def get_current_ram_mb():
    """
    Returns how much RAM the current Python process is using right now,
    in megabytes. We call this before/after each stage to see how much
    extra RAM that stage needed.
    """
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)


def time_stage(func, *args, num_runs=3, **kwargs):
    """
    Runs a function multiple times and records how long each run took.
    We do a warm-up run first (not counted) because the FIRST time any
    model runs, it is usually slower due to one-time setup costs. Only
    the runs AFTER warm-up reflect real, repeatable performance.
    """
    # Warm-up run (not timed)
    print("  (warm-up run, not counted)...")
    _ = func(*args, **kwargs)

    times = []
    for i in range(num_runs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        elapsed = end - start
        times.append(elapsed)
        print(f"  Run {i+1}/{num_runs}: {elapsed:.3f} sec")

    avg_time = sum(times) / len(times)
    return result, avg_time, times


def run_full_benchmark(image_path, prompt, output_json="cpu_benchmark_results.json", num_runs=3):
    print("=" * 60)
    print("CPU BENCHMARK - forcing device = CPU for everything")
    print("=" * 60)

    image = Image.open(image_path).convert("RGB")
    results = {"device": DEVICE, "prompt": prompt, "num_runs": num_runs, "stages": {}}

    ram_before_all = get_current_ram_mb()

    # ---------------- Stage 1: Grounding DINO ----------------
    print("\n[Stage 1] Grounding DINO")
    ram_before = get_current_ram_mb()
    g_processor, g_model, _ = load_dino()
    g_model = g_model.to(DEVICE)

    param_count, size_mb = get_model_size_mb(g_model)
    print(f"  Parameters: {param_count:,} | Approx size: {size_mb:.1f} MB")

    detections, avg_time, all_times = time_stage(
        detect_objects, image_path, prompt, g_processor, g_model, DEVICE, num_runs=num_runs
    )
    ram_after = get_current_ram_mb()

    results["stages"]["grounding_dino"] = {
        "avg_time_sec": round(avg_time, 4),
        "all_times_sec": [round(t, 4) for t in all_times],
        "parameters": param_count,
        "approx_size_mb": round(size_mb, 1),
        "ram_used_mb": round(ram_after - ram_before, 1),
    }

    if len(detections["boxes"]) == 0:
        print("No object detected - cannot continue benchmark.")
        return results

    best_index = int(detections["scores"].argmax())
    chosen_box = detections["boxes"][best_index].tolist()

    # ---------------- Stage 2: SAM2 ----------------
    print("\n[Stage 2] SAM2")
    ram_before = get_current_ram_mb()
    s_processor, s_model = load_sam2(DEVICE)

    param_count, size_mb = get_model_size_mb(s_model)
    print(f"  Parameters: {param_count:,} | Approx size: {size_mb:.1f} MB")

    mask, avg_time, all_times = time_stage(
        get_mask_from_box, image, chosen_box, s_processor, s_model, DEVICE, num_runs=num_runs
    )
    ram_after = get_current_ram_mb()

    results["stages"]["sam2"] = {
        "avg_time_sec": round(avg_time, 4),
        "all_times_sec": [round(t, 4) for t in all_times],
        "parameters": param_count,
        "approx_size_mb": round(size_mb, 1),
        "ram_used_mb": round(ram_after - ram_before, 1),
    }

    # ---------------- Stage 3: Diffusion Inpainting ----------------
    print("\n[Stage 3] Diffusion Inpainting")
    print("  WARNING: diffusion on CPU is expected to be VERY slow.")
    print("  Using fewer runs here since each one takes much longer.")

    ram_before = get_current_ram_mb()
    pipe = load_diffusion_inpainter(DEVICE)

    # The pipeline has multiple sub-models (U-Net, VAE, text encoder) -
    # we sum parameters across all of them to get total size
    total_params = 0
    for component_name in ["unet", "vae", "text_encoder"]:
        component = getattr(pipe, component_name, None)
        if component is not None:
            total_params += sum(p.numel() for p in component.parameters())
    size_mb = (total_params * 4) / (1024 ** 2)
    print(f"  Total parameters (unet+vae+text_encoder): {total_params:,} | Approx size: {size_mb:.1f} MB")

    # Diffusion is slow, so we use FEWER runs for this stage specifically,
    # otherwise the benchmark itself would take forever
    diffusion_runs = max(1, num_runs - 1)  # e.g. 3 -> 2 runs instead
    result_image, avg_time, all_times = time_stage(
        remove_object_diffusion, image, mask, pipe,
        num_runs=diffusion_runs, num_inference_steps=20  # fewer steps too, just for benchmarking speed
    )
    ram_after = get_current_ram_mb()

    results["stages"]["diffusion_inpainting"] = {
        "avg_time_sec": round(avg_time, 4),
        "all_times_sec": [round(t, 4) for t in all_times],
        "parameters": total_params,
        "approx_size_mb": round(size_mb, 1),
        "ram_used_mb": round(ram_after - ram_before, 1),
        "note": "measured with only 20 inference steps for speed - real usage may use 30+",
    }

    # ---------------- Totals ----------------
    ram_after_all = get_current_ram_mb()
    total_time = sum(stage["avg_time_sec"] for stage in results["stages"].values())
    total_params_all = sum(stage["parameters"] for stage in results["stages"].values())
    total_size_all = sum(stage["approx_size_mb"] for stage in results["stages"].values())

    results["totals"] = {
        "total_avg_time_sec": round(total_time, 4),
        "total_parameters": total_params_all,
        "total_approx_size_mb": round(total_size_all, 1),
        "total_ram_used_mb": round(ram_after_all - ram_before_all, 1),
    }

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for stage_name, stage_data in results["stages"].items():
        print(f"{stage_name:25s}: {stage_data['avg_time_sec']:.3f} sec | {stage_data['approx_size_mb']:.1f} MB")
    print(f"{'TOTAL':25s}: {total_time:.3f} sec | {total_size_all:.1f} MB")
    print(f"Total RAM used: {results['totals']['total_ram_used_mb']:.1f} MB")

    # Save everything to a JSON file so we have a permanent record for the report
    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to: {output_json}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--prompt", required=True, help="object to find, e.g. 'dog'")
    parser.add_argument("--output_json", default="cpu_benchmark_results.json")
    parser.add_argument("--num_runs", type=int, default=3)
    args = parser.parse_args()

    run_full_benchmark(args.image_path, args.prompt, args.output_json, args.num_runs)