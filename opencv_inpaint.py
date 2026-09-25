import cv2
import numpy as np
import torch
from PIL import Image

def remove_object(image: Image.Image, mask: np.ndarray, method="telea", inpaint_radius=5):
    """
    Removes an object from an image using OpenCV inpainting.
    """
    # 1. OpenCV uses BGR instead of RGB
    image_np = np.array(image)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    # 2. Convert boolean mask (True/False) to OpenCV's required uint8 (255/0) format
    mask_uint8 = (mask.astype(np.uint8)) * 255

    # 3. DILATION: Expand the mask slightly to prevent leaving a "ghost" outline 
    # A 5x5 kernel expands the edges by a few pixels
    kernel = np.ones((5, 5), np.uint8)
    mask_expanded = cv2.dilate(mask_uint8, kernel, iterations=1)

    # 4. Select the algorithm
    if method == "telea":
        cv_method = cv2.INPAINT_TELEA
    elif method == "ns":
        cv_method = cv2.INPAINT_NS
    else:
        raise ValueError("Method must be either 'telea' or 'ns'")

    # 5. Apply the inpainting algorithm
    result_bgr = cv2.inpaint(image_bgr, mask_expanded, inpaintRadius=inpaint_radius, flags=cv_method)

    # 6. Convert back to standard RGB for PIL
    result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(result_rgb)

if __name__ == "__main__":
    import argparse
    # Updated imports to match our clean 2nd-year codebase
    from grounding import load_model as load_dino, detect_objects
    from segment_sam2 import load_sam2, get_mask_from_box

    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--prompt", required=True, help="Object to remove, e.g. 'dog'")
    parser.add_argument("--output_path", default="removed_result.png")
    parser.add_argument("--method", default="telea", choices=["telea", "ns"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    image = Image.open(args.image_path).convert("RGB")

    # --- Stage 1: Grounding DINO ---
    print("\n[Stage 1] Locating the object...")
    g_processor, g_model, _ = load_dino()
    detections = detect_objects(args.image_path, args.prompt, g_processor, g_model, device)

    if len(detections["boxes"]) == 0:
        print("No object found for that prompt.")
        exit()

    best_index = int(detections["scores"].argmax())
    chosen_box = detections["boxes"][best_index].tolist()

    # --- Stage 2: SAM 2 ---
    print("\n[Stage 2] Generating precise mask...")
    s_processor, s_model = load_sam2(device)
    mask = get_mask_from_box(image, chosen_box, s_processor, s_model, device)

    # --- Stage 3: OpenCV Inpainting ---
    print(f"\n[Stage 3] Erasing object using {args.method.upper()}...")
    result_image = remove_object(image, mask, method=args.method)
    result_image.save(args.output_path)

    print(f"\nDone! Clean image saved to: {args.output_path}")