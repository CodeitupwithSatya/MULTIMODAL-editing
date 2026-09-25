import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

MODEL_NAME = "IDEA-Research/grounding-dino-tiny"  # smallest variant — good CPU-footprint starting point


def load_grounding_dino(device="cuda"):
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    return processor, model


def get_box(image: Image.Image, text_prompt: str, processor, model, device="cuda", box_threshold=0.3, text_threshold=0.25):
    # Grounding DINO expects prompts lowercased and ending with a period
    prompt = text_prompt.lower().strip()
    if not prompt.endswith("."):
        prompt += "."

    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[image.size[::-1]],  # (height, width)
    )[0]

    return results  # dict with "boxes", "scores", "labels"


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = load_grounding_dino(device)

    image = Image.open(args.image_path).convert("RGB")
    results = get_box(image, args.prompt, processor, model, device)

    print(f"Detections for prompt '{args.prompt}':")
    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        print(f"  Label: {label} | Score: {score:.3f} | Box: {box.tolist()}")