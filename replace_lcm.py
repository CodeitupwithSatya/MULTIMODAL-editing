# replace_lcm.py
# OPTIMIZATION STAGE 1: speed up the diffusion stage using LCM-LoRA.
# DINO (find object) and SAM2 (exact mask) stay exactly the same.
# Only the diffusion step changes: instead of ~30 denoising steps we use
# ~4, because the LCM-LoRA teaches the model to "jump" to the answer faster.
#
# This script does BOTH jobs:
#   - if --replace_with is given -> object REPLACEMENT
#   - if it is left out          -> object REMOVAL

import argparse
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from diffusers import StableDiffusionInpaintPipeline, LCMScheduler

from grounding import load_model as load_dino, detect_objects
from sam2 import load_sam2, get_mask_from_box

BASE_MODEL = "runwayml/stable-diffusion-inpainting"
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"


# ---------------------------------------------------------------
# Small helper functions for masks
# ---------------------------------------------------------------

def to_bool_mask(mask):
    """
    Our masks can arrive as a PIL image or as a numpy array depending on
    which script produced them. To avoid type bugs, we convert everything
    to ONE format: a 2D numpy array of True/False.
    """
    if isinstance(mask, Image.Image):
        return np.array(mask.convert("L")) > 127
    return np.squeeze(np.asarray(mask)).astype(bool)


def get_mask_size(mask):
    """Width and height of the region where the mask is True."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0, 0
    width = int(xs.max() - xs.min() + 1)
    height = int(ys.max() - ys.min() + 1)
    return width, height


def get_adaptive_dilation(width, height, factor, min_pixels, max_pixels):
    """
    Bigger objects need more dilation, small objects need less.
    We take a fraction (factor) of the object's biggest side, then clamp
    it between min_pixels and max_pixels so it never gets silly.
    """
    biggest_side = max(width, height)
    dilation = int(biggest_side * factor)
    return max(min_pixels, min(dilation, max_pixels))


def dilate_mask(mask, dilation_pixels):
    """
    Grow the mask outward a little so we also cover the object's edges and
    shadow. An elliptical kernel grows the mask evenly in all directions
    (a square kernel grows corners more than sides).
    """
    mask_uint8 = mask.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_pixels, dilation_pixels))
    dilated = cv2.dilate(mask_uint8, kernel, iterations=1)
    return dilated > 0


def resize_for_diffusion(image, max_side=512):
    """
    Stable Diffusion 1.5 works best around 512 pixels, and the width and
    height must be multiples of 8. We keep the aspect ratio the same
    (so nothing looks stretched) and round each side to a multiple of 8.
    """
    w, h = image.size
    scale = max_side / max(w, h)
    new_w = max(8, int(round(w * scale / 8)) * 8)
    new_h = max(8, int(round(h * scale / 8)) * 8)
    return image.resize((new_w, new_h), Image.LANCZOS)


# ---------------------------------------------------------------
# Loading the LCM inpainting pipeline
# ---------------------------------------------------------------

def load_lcm_inpainter(device="cpu", fuse_lora=True, use_safety_checker=False):
    """
    Loads the normal SD inpainting model and then plugs in the LCM-LoRA.

    fuse_lora: a LoRA is a small set of EXTRA weights added on top of the
        base model. If we leave it separate, every forward pass does extra
        math. "Fusing" merges those extra weights INTO the base weights
        once, so inference is faster afterwards.

    use_safety_checker: the default pipeline also loads a CLIP model that
        filters NSFW images. It costs RAM and time, and it is not needed
        for aerial-image editing, so we turn it off by default. This is a
        deliberate choice and we should mention it in the report.
    """
    dtype = torch.float32 if device == "cpu" else torch.float16

    extra_args = {}
    if not use_safety_checker:
        extra_args = {"safety_checker": None, "requires_safety_checker": False}

    print("Loading base Stable Diffusion Inpainting model...")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        BASE_MODEL, torch_dtype=dtype, **extra_args
    )

    # The normal scheduler needs ~30 steps. LCM needs its own scheduler,
    # otherwise 4 steps would give garbage.
    print("Swapping to LCMScheduler...")
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

    print("Loading LCM-LoRA weights...")
    pipe.load_lora_weights(LCM_LORA)

    if fuse_lora:
        print("Fusing LoRA into the base weights (faster inference)...")
        pipe.fuse_lora()
        # After fusing, the separate LoRA copy is no longer needed.
        # Removing it frees a little memory. If your diffusers version
        # complains about this line, you can safely delete it.
        pipe.unload_lora_weights()

    pipe = pipe.to(device)
    return pipe


# ---------------------------------------------------------------
# The actual edit (removal or replacement)
# ---------------------------------------------------------------

def edit_object_lcm(image, mask, pipe, old_object_name, new_object_description=None,
                    num_inference_steps=4, guidance_scale=1.5, seed=42, feather_pixels=4):
    """
    image: original PIL image
    mask:  mask of the OLD object (numpy or PIL)
    new_object_description: what to draw instead. If None -> removal mode.

    NOTE about guidance_scale: above 1.0, diffusers runs the model twice per
    step (with and without the prompt) - that is slower, but it is what
    makes the negative prompt work. At exactly 1.0 it is about 2x cheaper
    per step, but the negative prompt is ignored.
    """
    original_size = image.size  # (width, height)
    removal_mode = new_object_description is None

    mask = to_bool_mask(mask)
    obj_w, obj_h = get_mask_size(mask)

    # Removal needs to erase every trace of the object, so we grow the mask
    # more. Replacement only needs room for the new object.
    if removal_mode:
        dilation = get_adaptive_dilation(obj_w, obj_h, factor=0.10, min_pixels=10, max_pixels=60)
        prompt = "empty background, natural scene, seamless, high quality photo"
        negative_prompt = f"{old_object_name}, object, shadow, artifact, blurry"
    else:
        dilation = get_adaptive_dilation(obj_w, obj_h, factor=0.05, min_pixels=5, max_pixels=30)
        prompt = f"{new_object_description}, realistic, detailed, high quality photo"
        negative_prompt = f"{old_object_name}, deformed, blurry, low quality"

    print(f"Mode: {'REMOVAL' if removal_mode else 'REPLACEMENT'} | mask dilation: {dilation}px")

    dilated_mask = dilate_mask(mask, dilation)
    mask_pil = Image.fromarray(dilated_mask.astype(np.uint8) * 255)

    # Resize image + mask to the size the diffusion model likes.
    # NEAREST for the mask keeps it strictly black/white (no grey blur).
    image_small = resize_for_diffusion(image)
    mask_small = mask_pil.resize(image_small.size, Image.NEAREST)

    # Fixed seed = same result every run, so timing/quality comparisons
    # between experiments are fair.
    generator = torch.Generator(device="cpu").manual_seed(seed)

    print(f"Running LCM diffusion (steps={num_inference_steps}, guidance={guidance_scale})...")
    result_small = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=image_small,
        mask_image=mask_small,
        height=image_small.height,
        width=image_small.width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    ).images[0]

    result = result_small.resize(original_size, Image.LANCZOS)

    # --- Compositing ---
    # The model redraws the WHOLE image, which slightly damages the parts we
    # never wanted to touch. So we blend: inside the mask use the new pixels,
    # outside use the original pixels. Blurring the mask a little (feather)
    # makes the seam gradual instead of a hard edge.
    alpha = mask_pil.filter(ImageFilter.GaussianBlur(feather_pixels))
    alpha_np = np.array(alpha).astype(np.float32) / 255.0
    alpha_np = alpha_np[:, :, None]  # add a channel axis so it broadcasts over RGB

    original_np = np.array(image).astype(np.float32)
    result_np = np.array(result).astype(np.float32)
    final_np = original_np * (1 - alpha_np) + result_np * alpha_np

    return Image.fromarray(final_np.clip(0, 255).astype(np.uint8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--find_prompt", required=True, help="object to find, e.g. 'car'")
    parser.add_argument("--replace_with", default=None,
                        help="what to draw instead. Leave out to REMOVE the object.")
    parser.add_argument("--output_path", default="lcm_result.png")
    parser.add_argument("--steps", type=int, default=4, help="LCM works with 4 to 8 steps")
    parser.add_argument("--guidance", type=float, default=1.5,
                        help="1.0 = fastest (negative prompt ignored), 1.0-2.0 is the LCM range")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feather", type=int, default=4)
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads to use (set it to keep benchmarks comparable)")
    parser.add_argument("--no_fuse", action="store_true", help="skip LoRA fusing (for ablation)")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device.upper()} | CPU threads: {torch.get_num_threads()}")

    image = Image.open(args.image_path).convert("RGB")
    timings = {}

    # --- Stage 1: Grounding DINO ---
    print("\n[Stage 1] Grounding DINO...")
    start = time.time()
    g_processor, g_model, _ = load_dino()
    detections = detect_objects(args.image_path, args.find_prompt, g_processor, g_model, device)
    timings["dino"] = time.time() - start

    if len(detections["boxes"]) == 0:
        print("No objects found for that prompt.")
        exit()

    # --- Stage 2: SAM2 (one mask per detected box, then merge them) ---
    print("\n[Stage 2] SAM2...")
    start = time.time()
    s_processor, s_model = load_sam2(device)

    combined_mask = np.zeros((image.height, image.width), dtype=bool)
    used_boxes = 0
    for box, score in zip(detections["boxes"], detections["scores"]):
        if float(score) > args.threshold:
            single_mask = to_bool_mask(get_mask_from_box(image, box.tolist(), s_processor, s_model, device))
            if single_mask.shape != combined_mask.shape:
                print(f"Warning: mask shape {single_mask.shape} != image shape {combined_mask.shape}, skipping")
                continue
            combined_mask |= single_mask  # logical OR merges the masks
            used_boxes += 1
    timings["sam2"] = time.time() - start

    if used_boxes == 0:
        print("No detections passed the confidence threshold.")
        exit()
    print(f"Merged {used_boxes} mask(s).")

    # --- Stage 3: LCM diffusion ---
    print("\n[Stage 3] LCM diffusion...")
    start = time.time()
    pipe = load_lcm_inpainter(device, fuse_lora=not args.no_fuse)
    timings["diffusion_load"] = time.time() - start

    start = time.time()
    result_image = edit_object_lcm(
        image, combined_mask, pipe,
        old_object_name=args.find_prompt,
        new_object_description=args.replace_with,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
        feather_pixels=args.feather,
    )
    timings["diffusion_inference"] = time.time() - start

    result_image.save(args.output_path)

    print("\n--- Timing summary (seconds) ---")
    for stage, seconds in timings.items():
        print(f"{stage:22s}: {seconds:.2f}")
    print(f"\nDone! Result saved to: {args.output_path}")