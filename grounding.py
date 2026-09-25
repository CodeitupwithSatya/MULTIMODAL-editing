import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# We use the tiny model because it's best for CPU performance
MODEL_NAME = "IDEA-Research/grounding-dino-tiny"


def load_model():
    """Loads the processor and the model into memory."""
    print("Loading Grounding DINO model...")
    # Determine if we have a GPU, otherwise use CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_NAME).to(device)
    model.eval() # Set model to evaluation mode
    
    return processor, model, device


def detect_objects(image_path, text_prompt, processor, model, device):
    """Detects objects in an image based on a text prompt."""
    
    # 1. Load the image
    image = Image.open(image_path).convert("RGB")
    
    # 2. Format the prompt (Grounding DINO needs lowercase and a period at the end)
    prompt = text_prompt.lower().strip()
    if not prompt.endswith("."):
        prompt += "."
        
    print(f"Running detection for: '{prompt}'")

    # 3. Prepare inputs
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)

    # 4. Run the model without calculating gradients (saves memory/time)
    with torch.no_grad():
        outputs = model(**inputs)

    # 5. Extract bounding boxes using the correct argument name 'threshold'
    results = processor.post_process_grounded_object_detection(
        outputs=outputs,
        input_ids=inputs.input_ids,
        threshold=0.3,         # Replaced 'box_threshold' with 'threshold'
        text_threshold=0.25,
        target_sizes=[image.size[::-1]] # Image size as (height, width)
    )[0]

    return results


if __name__ == "__main__":
    import argparse
    
    # Setup command line arguments
    parser = argparse.ArgumentParser(description="Run Grounding DINO on an image.")
    parser.add_argument("--image_path", type=str, required=True, help="Path to the image file")
    parser.add_argument("--prompt", type=str, required=True, help="What to look for (e.g., 'car')")
    args = parser.parse_args()

    # Load everything
    processor, model, device = load_model()

    # Get results
    results = detect_objects(args.image_path, args.prompt, processor, model, device)

    # Print the findings in a clean way
    print("\n--- Detection Results ---")
    
    # Check if anything was found
    if len(results["scores"]) == 0:
        print("No objects found matching the prompt.")
    else:
        for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
            # Convert tensors to standard Python numbers and lists for easy reading
            score_val = score.item()
            box_coords = [round(c, 2) for c in box.tolist()]
            
            print(f"Object: {label}")
            print(f"Confidence: {score_val:.2f}")
            print(f"Coordinates [x_min, y_min, x_max, y_max]: {box_coords}")
            print("-" * 25)