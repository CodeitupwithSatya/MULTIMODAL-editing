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

def dilate_mask_adaptive(mask, adaptive_factor=0.1, min_pixels=10, max_pixels=60):
    """
    Dynamically dilates the mask based on the actual size of the masked object.
    """
    # Find the bounding box of the True pixels in the mask
    y_indices, x_indices = np.where(mask)
    if len(y_indices) == 0 or len(x_indices) == 0:
        return mask  # Fallback if mask is entirely empty
        
    box_width = x_indices.max() - x_indices.min()
    box_height = y_indices.max() - y_indices.min()
    
    # Calculate dilation as a percentage of the largest dimension
    calculated_dilation = int(max(box_width, box_height) * adaptive_factor)
    
    # Clamp the dilation so it doesn't get ridiculously small or large
    dilation_pixels = max(min_pixels, min(calculated_dilation, max_pixels))
    print(f"Adaptive mask dilation calculated at: {dilation_pixels}px")
    
    mask_uint8 = (mask.astype(np.uint8)) * 255
    kernel = np.ones((dilation_pixels, dilation_pixels), np.uint8)
    dilated = cv2.dilate(mask_uint8, kernel, iterations=1)
    
    return dilated.astype(bool)

def remove_object_diffusion(image, mask, pipe, prompt=None, negative_prompt=None,
                            num_inference_steps=30, guidance_scale=8.5):
    
    original_size = image.size 

    if prompt is None:
        prompt = "empty green grass, plain background, natural scene, high quality photo, seamless"
    if negative_prompt is None:
        negative_prompt = "dog, animal, pet, creature, living being, object, shadow, silhouette"

    # Use the new adaptive dilation
    mask_dilated = dilate_mask_adaptive(mask, adaptive_factor=0.1)
    mask_image = Image.fromarray((mask_dilated.astype(np.uint8)) * 255)

    image_resized = image.resize((512, 512))
    mask_resized = mask_image.resize((512, 512))

    print(f"Running diffusion ({num_inference_steps} steps, guidance: {guidance_scale})...")

    # Fixed the dead-code bug: now strictly using the guidance_scale parameter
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
    mask_np = mask_dilated

    final_np = original_np.copy()
    final_np[mask_np] = result_np[mask_np]

    return Image.fromarray(final_np)


if __name__ == "__main__":
    import argparse
    # Ensuring imports match our actual local file structures exactly
    from grounding import load_model as load_dino, detect_objects
    from segment_sam2 import load_sam2, get_mask_from_box

    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--prompt", required=True, help="object to remove, e.g. 'dog'")
    parser.add_argument("--output_path", default="removed_diffusion.png")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=8.5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image = Image.open(args.image_path).convert("RGB")

    print("\n[Stage 1] Grounding DINO...")
    g_processor, g_model, _ = load_dino()
    # detect_objects securely expects the string path based on our earlier rewrite
    detections = detect_objects(args.image_path, args.prompt, g_processor, g_model, device)

    if len(detections["boxes"]) == 0:
        print("No object found for that prompt.")
        exit()

    best_index = int(detections["scores"].argmax())
    chosen_box = detections["boxes"][best_index].tolist()

    print("\n[Stage 2] SAM 2...")
    s_processor, s_model = load_sam2(device)
    mask = get_mask_from_box(image, chosen_box, s_processor, s_model, device)

    print("\n[Stage 3] Diffusion inpainting...")
    pipe = load_diffusion_inpainter(device)
    # Passing the guidance scale properly from arguments
    result_image = remove_object_diffusion(
        image, mask, pipe, 
        num_inference_steps=args.steps,
        guidance_scale=args.guidance
    )

    result_image.save(args.output_path)
    print(f"\nDone! Result saved to: {args.output_path}")