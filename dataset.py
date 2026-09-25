# dataset.py
# This script builds a SMALL sample of test images for Task 02, pulled from
# the same VRSBench dataset we used in Task 01. We are NOT training anything
# here - we just want a handful of real satellite/aerial images to run our
# object removal/replacement pipeline on, instead of random internet photos.
#
# We also save each image's original caption alongside it. This is useful
# because the caption often mentions objects actually present in the image
# (like "vehicles" or "toll station") - giving us a hint for realistic
# text prompts to test our pipeline with, instead of guessing blindly.

import os
import json
import random
import zipfile
from huggingface_hub import hf_hub_download, login


def ensure_full_data_downloaded(cache_dir="/kaggle/working/vrsbench_full"):
    """
    Downloads the full VRSBench images + annotations (same as Task 01),
    but into THIS repo's own folder, since Task 02 is a separate project
    and should not depend on files from the Task 01 repo/session.
    """
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    os.makedirs(cache_dir, exist_ok=True)

    images_dir = os.path.join(cache_dir, "Images_train")
    if not os.path.exists(images_dir):
        print("Downloading + extracting VRSBench images (one-time)...")
        zip_path = hf_hub_download(
            repo_id="xiang709/VRSBench", filename="Images_train.zip", repo_type="dataset"
        )
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(cache_dir)
    else:
        print("Full VRSBench images already downloaded, skipping.")

    json_path = os.path.join(cache_dir, "VRSBench_train.json")
    if not os.path.exists(json_path):
        print("Downloading VRSBench annotations...")
        ann_path = hf_hub_download(
            repo_id="xiang709/VRSBench", filename="VRSBench_train.json", repo_type="dataset"
        )
        import shutil
        shutil.copy(ann_path, json_path)
    else:
        print("Annotations already downloaded, skipping.")

    return json_path, images_dir


def build_micro_dataset(num_samples=20, seed=42,
                         output_dir="/kaggle/working/repo/micro_dataset",
                         cache_dir="/kaggle/working/vrsbench_full"):
    """
    Picks a small, RANDOM set of images (num_samples of them) from the full
    VRSBench dataset, copies just those images into our own small folder,
    and saves a metadata.json listing each image's filename + caption.

    We deliberately keep this small (like 20 images) because we don't need
    thousands of test images for a CPU-editing demo - we just need a
    realistic, varied handful to show the pipeline works and to run our
    benchmark/quality checks on.
    """

    json_path, full_images_dir = ensure_full_data_downloaded(cache_dir)

    print("\nLoading annotations to pick caption-labeled images...")
    with open(json_path, "r") as f:
        all_annotations = json.load(f)

    # Just like in Task 01, we filter for entries that are captioning-type,
    # because those give us clean, human-written descriptions of the scene -
    # useful for picking realistic prompts later.
    caption_entries = []
    for ann in all_annotations:
        if "[caption]" in ann["conversations"][0]["value"]:
            caption_entries.append({
                "image": ann["image"],
                "caption": ann["conversations"][1]["value"],
            })

    print(f"Found {len(caption_entries)} total captioned images.")

    # Pick a random, but REPRODUCIBLE (fixed seed), sample of images
    random.Random(seed).shuffle(caption_entries)
    selected = caption_entries[:num_samples]

    # Make our own small output folder for these test images
    os.makedirs(output_dir, exist_ok=True)
    images_output_dir = os.path.join(output_dir, "images")
    os.makedirs(images_output_dir, exist_ok=True)

    metadata = []

    print(f"\nCopying {len(selected)} images into micro dataset...")
    for entry in selected:
        src_path = os.path.join(full_images_dir, entry["image"])

        if not os.path.exists(src_path):
            # Some VRSBench images live in a slightly different subfolder
            # structure - this fallback handles that, same trick we used
            # in Task 01's dataset.py
            src_path = os.path.join(os.path.dirname(full_images_dir), entry["image"])

        if not os.path.exists(src_path):
            print(f"  Skipping {entry['image']} - file not found.")
            continue

        dest_path = os.path.join(images_output_dir, entry["image"])

        import shutil
        shutil.copy(src_path, dest_path)

        metadata.append({
            "image_filename": entry["image"],
            "caption": entry["caption"],
        })

    # Save metadata so we always know which caption goes with which image
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDone! Micro dataset saved to: {output_dir}")
    print(f"  {len(metadata)} images copied")
    print(f"  Metadata saved to: {metadata_path}")

    return output_dir, metadata_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="/kaggle/working/repo/micro_dataset")
    args = parser.parse_args()

    output_dir, metadata_path = build_micro_dataset(
        num_samples=args.num_samples,
        seed=args.seed,
        output_dir=args.output_dir,
    )

    # Print a quick preview so we can immediately see what we got
    print("\n--- Sample of micro dataset ---")
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    for entry in metadata[:5]:
        print(f"\nImage: {entry['image_filename']}")
        print(f"Caption: {entry['caption']}")