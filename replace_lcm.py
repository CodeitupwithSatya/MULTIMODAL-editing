# replace_lcm.py
# OPTIMIZATION STAGE 1: Latent Consistency Models (LCM)
# This script keeps DINO and SAM2 the same, but accelerates the Diffusion 
# stage by using an LCM LoRA to reduce inference steps from 30 down to 4.

import torch
import cv2
import numpy as np
from PIL import Image
import argparse
from diffusers import StableDiffusionInpaintPipeline, LCMScheduler

# Reuse detection and segmentation modules
from grounding import load_model as load_dino, detect_objects
from sam2 import load_sam2, get_mask_from_box


def get_adaptive_dilation(width, height, factor=0.05, min_pixels=5, max_pixels=30):
    """Dynamically scales mask dilation based on the target object's dimensions."""
    dim = max(width, height)
    dilation = int(dim * factor)
    return max(min_pixels, min(dilation, max_pixels))

def load_lcm_inpainter(device="cpu"):
    """
    Loads the standard inpainting model, but injects the LCM-LoRA weights 
    and swaps the scheduler for extreme low-step acceleration.
    """
    print("Loading base Stable Diffusion Inpainting model...")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        torch_dtype=torch.float32 if device == "cpu" else torch.float16
    ).to(device)

    print("Injecting LCM LoRA weights for step distillation...")
    # This LoRA teaches the model to finish in 4-8 steps
    pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
    
    print("Swapping to LCMScheduler...")
    # The standard PNDM/DDIM scheduler won't work with 4 steps. We MUST use LCMScheduler.
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    
    # Optional memory optimization if on GPU, otherwise safe to ignore
    if device == "cuda":
        pipe.enable_attention_slicing()

    return pipe

def replace_object_lcm(image, mask, pipe, old_object_name, new_object_description, num_inference_steps=4, guidance_scale=1.5):
    """
    Executes the generation using LCM parameters.
    Notice the default steps=4 and guidance=1.5 - this is critical for LCM.
    """
    # 1. Dilate mask adaptively
    bbox = mask.getbbox()
    if bbox:
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        dilation_amount = get_adaptive_dilation(w, h, factor=0.05, min_pixels=5, max_pixels=30)
    else:
        dilation_amount = 15

    # OpenCV dilation logic
    import cv2
    import numpy as np
    mask_np = np.array(mask.convert("L"))
    kernel = np.ones((dilation_amount, dilation_amount), np.uint8)
    dilated_mask_np = cv2.dilate(mask_np, kernel, iterations=1)
    dilated_mask = Image.fromarray(dilated_mask_np)

    # 2. Dynamic Negative Prompting
    negative_prompt = f"{old_object_name}, bad anatomy, deformed, ugly, unrealistic, poorly drawn"

    # 3. LCM Generation
    print(f"Generating replacement using LCM (Steps: {num_inference_steps}, Guidance: {guidance_scale})...")
    result = pipe(
        prompt=new_object_description,
        negative_prompt=negative_prompt,
        image=image,
        mask_image=dilated_mask,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
    ).images[0]

    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--find_prompt", required=True)
    parser.add_argument("--replace_with", required=True)
    parser.add_argument("--output_path", default="lcm_replaced_result.png")
    parser.add_argument("--steps", type=int, default=4, help="LCM usually needs 4 to 8 steps max.")
    parser.add_argument("--guidance", type=float, default=1.5, help="LCM needs low guidance (1.0 to 2.0).")
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running LCM testing on: {device.upper()}")
    
    image = Image.open(args.image_path).convert("RGB")

    # --- STAGE 1: DINO ---
    print("\n[Stage 1] Grounding DINO...")
    g_processor, g_model, _ = load_dino()
    detections = detect_objects(args.image_path, args.find_prompt, g_processor, g_model, device)

    if len(detections["boxes"]) == 0:
        print("No objects found.")
        exit()

    # --- STAGE 2: SAM 2 ---
    print("\n[Stage 2] SAM 2...")
    s_processor, s_model = load_sam2(device)
    
    combined_mask = None
    for box, score in zip(detections["boxes"], detections["scores"]):
        if score > args.threshold:
            single_mask = get_mask_from_box(image, box.tolist(), s_processor, s_model, device)
            if combined_mask is None:
                combined_mask = single_mask
            else:
                import numpy as np
                # Bitwise OR to combine masks natively in PIL
                combined_mask = Image.fromarray(np.array(combined_mask) | np.array(single_mask))
            
    if combined_mask is None:
        print("No detections passed confidence threshold.")
        exit()

    # --- STAGE 3: LCM Diffusion ---
    print("\n[Stage 3] LCM Diffusion Replacement...")
    pipe = load_lcm_inpainter(device)
    
    result_image = replace_object_lcm(
        image, combined_mask, pipe, 
        old_object_name=args.find_prompt,
        new_object_description=args.replace_with,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance
    )

    result_image.save(args.output_path)
    print(f"\nDone! Accelerated result saved to: {args.output_path}")