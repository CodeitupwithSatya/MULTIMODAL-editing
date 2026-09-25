import torch
import numpy as np
from PIL import Image
from transformers import Sam2Processor, Sam2Model

# Smallest SAM2 checkpoint for CPU constraints
SAM2_MODEL_NAME = "facebook/sam2.1-hiera-tiny"

def load_sam2(device="cuda"):
    print(f"Loading SAM2 model: {SAM2_MODEL_NAME} ...")
    processor = Sam2Processor.from_pretrained(SAM2_MODEL_NAME)
    model = Sam2Model.from_pretrained(SAM2_MODEL_NAME).to(device)
    model.eval()
    return processor, model

def get_mask_from_box(image, box, processor, model, device="cuda"):
    """
    Takes a bounding box and returns a precise pixel-level boolean mask.
    """
    # SAM2 expects boxes in the format [[[x1, y1, x2, y2]]] for a single image/box
    inputs = processor(
        images=image,
        input_boxes=[[box]],
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # SAM2 post-processing only requires the predicted masks and original sizes
    masks = processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu()
    )[0]  # [0] grabs the masks for our single image

    # Extract the IoU (Intersection over Union) confidence scores
    scores = outputs.iou_scores.cpu().numpy().squeeze()

    # SAM2 predicts 3 candidate masks per box; we pick the highest scored one
    if scores.ndim == 0:
        best_mask_index = 0
    else:
        best_mask_index = int(np.argmax(scores))

    # masks shape is (num_boxes, num_candidates, H, W)
    # [0] = first box, [best_mask_index] = best candidate mask
    chosen_mask = masks[0][best_mask_index]
    
    # Convert to boolean numpy array
    chosen_mask = chosen_mask.numpy().astype(bool)

    return chosen_mask

if __name__ == "__main__":
    import argparse
    from grounding import load_model, detect_objects # Updated to match our new grounding.py

    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output_path", default="sam2_mask.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image = Image.open(args.image_path).convert("RGB")

    # --- Stage 1: Grounding DINO ---
    print("\n[Stage 1] Running Grounding DINO...")
    g_processor, g_model, _ = load_model()
    detections = detect_objects(args.image_path, args.prompt, g_processor, g_model, device)

    if len(detections["boxes"]) == 0:
        print("No object found matching that prompt.")
        exit()

    best_index = int(detections["scores"].argmax())
    chosen_box = detections["boxes"][best_index].tolist()
    print(f"Best box found: {chosen_box} (score: {detections['scores'][best_index]:.3f})")

    # --- Stage 2: SAM 2 ---
    print("\n[Stage 2] Running SAM 2...")
    s_processor, s_model = load_sam2(device)
    final_mask = get_mask_from_box(image, chosen_box, s_processor, s_model, device)

    # Save and calculate coverage
    mask_as_image = Image.fromarray((final_mask * 255).astype(np.uint8))
    mask_as_image.save(args.output_path)
    
    coverage_percent = (final_mask.sum() / final_mask.size) * 100
    print(f"Mask saved to: {args.output_path}")
    print(f"Coverage: {coverage_percent:.1f}% of total image area.")