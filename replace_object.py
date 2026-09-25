import torch
import numpy as np
import cv2
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline

DIFFUSION_MODEL_NAME = "runwayml/stable-diffusion-inpainting"

def load_diffusion_inpainter(device="cuda"):
    print(f"Loading diffusion model: {DIFFUSION_MODEL_NAME} ...")
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        DIFFUSION_MODEL_NAME,
        torch_dtype=dtype,
    )
    pipe = pipe.to(device)
    print("Diffusion model loaded successfully.")
    return pipe

def dilate_mask_adaptive(mask, adaptive_factor=0.05, min_pixels=5, max_pixels=30):
    """
    Dynamically dilates the mask based on object size, tuned specifically 
    for replacement (less aggressive than removal).
    """
    y_indices, x_indices = np.where(mask)
    if len(y_indices) == 0 or len(x_indices) == 0:
        return mask
        
    box_width = x_indices.max() - x_indices.min()
    box_height = y_indices.max() - y_indices.min()
    
    calculated_dilation = int(max(box_width, box_height) * adaptive_factor)
    dilation_pixels = max(min_pixels, min(calculated_dilation, max_pixels))
    
    print(f"Adaptive replacement dilation calculated at: {dilation_pixels}px")
    
    mask_uint8 = (mask.astype(np.uint8)) * 255
    kernel = np.ones((dilation_pixels, dilation_pixels), np.uint8)
    dilated = cv2.dilate(mask_uint8, kernel, iterations=1)
    
    return dilated.astype(bool)

def replace_object(image, mask, pipe, old_object_name, new_object_description,
                   num_inference_steps=30, guidance_scale=8.5):
    
    original_size = image.size

    # Positive prompt focuses entirely on the new requested object
    prompt = f"{new_object_description}, high quality photo, realistic, detailed, seamless"
    
    # Dynamic negative prompt explicitly bans the old object to break shape bias
    negative_prompt = f"{old_object_name}, blurry, distorted, low quality, deformed, unrealistic"

    mask_dilated = dilate_mask_adaptive(mask, adaptive_factor=0.05)
    mask_image = Image.fromarray((mask_dilated.astype(np.uint8)) * 255)

    image_resized = image.resize((512, 512))
    mask_resized = mask_image.resize((512, 512))

    print(f"Running diffusion replacement ({num_inference_steps} steps, guidance: {guidance_scale})...")
    print(f"Target: Replacing '{old_object_name}' with '{new_object_description}'")

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=image_resized,
        mask_image=mask_resized,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
    ).images[0]

    result_resized = result.resize(original_size)

    # Compositing step
    original_np = np.array(image)
    result_np = np.array(result_resized)
    
    final_np = original_np.copy()
    final_np[mask_dilated] = result_np[mask_dilated]

    return Image.fromarray(final_np)


if __name__ == "__main__":
    import argparse
    import numpy as np
    from grounding import load_model as load_dino, detect_objects
    from sam2 import load_sam2, get_mask_from_box

    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--find_prompt", required=True, help="object to find and replace, e.g. 'dog'")
    parser.add_argument("--replace_with", required=True, help="what to put instead, e.g. 'a red bicycle'")
    parser.add_argument("--output_path", default="replaced_result.png")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=8.5)
    parser.add_argument("--threshold", type=float, default=0.25, help="confidence threshold for detection")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image = Image.open(args.image_path).convert("RGB")

    print("\n[Stage 1] Grounding DINO...")
    g_processor, g_model, _ = load_dino()
    detections = detect_objects(args.image_path, args.find_prompt, g_processor, g_model, device)

    if len(detections["boxes"]) == 0:
        print("No objects found for that prompt.")
        exit()

    print("\n[Stage 2] SAM 2 (Processing all detected objects)...")
    s_processor, s_model = load_sam2(device)
    
    combined_mask = None
    valid_detections = 0
    
    # Loop through all detections and combine their masks if they pass the threshold
    for box, score in zip(detections["boxes"], detections["scores"]):
        if score > args.threshold:
            single_mask = get_mask_from_box(image, box.tolist(), s_processor, s_model, device)
            if combined_mask is None:
                combined_mask = single_mask
            else:
                combined_mask = combined_mask | single_mask
            valid_detections += 1
            
    if valid_detections == 0:
        print(f"Objects found, but none met the confidence threshold of {args.threshold}.")
        exit()
        
    print(f"Successfully masked {valid_detections} object(s).")

    print("\n[Stage 3] Diffusion Replacement...")
    pipe = load_diffusion_inpainter(device)
    
    result_image = replace_object(
        image, combined_mask, pipe, 
        old_object_name=args.find_prompt,
        new_object_description=args.replace_with,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance
    )

    result_image.save(args.output_path)
    print(f"\nDone! Result saved to: {args.output_path}")