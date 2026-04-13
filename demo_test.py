import json
import random
import shutil
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

"""
Small demo script for the mini-project submission.

What it does:
1. Creates a small sample dataset automatically from the local data folder
2. Loads the trained model checkpoint
3. Runs inference on the sampled images
4. Prints predictions to the terminal
5. Saves a figure and a json file with the results
"""

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
CHECKPOINT_PATH = PROJECT_DIR / "best_model.pt"

# Output folder for the small demo subset and predictions
DEMO_DIR = PROJECT_DIR / "demo_samples"
RESULTS_JSON = PROJECT_DIR / "demo_predictions.json"
RESULTS_FIGURE = PROJECT_DIR / "demo_predictions.png"

# Number of images to sample
KNOWN_IMAGES_PER_CLASS = 3
BADLANDS_IMAGES = 3

# Fixed seed so the same images are chosen every time
SEED = 42

CLASS_MAP = {
    "biome_1": "Plains",
    "biome_2": "Desert",
    "biome_3": "Mountains",
    "biome_4": "Forest",
    "biome_5": "Taiga",
    "biome_12": "Snowy Tundra",
    "biome_35": "Savanna",
}
#Holdout subset
BADLANDS_MAP = {
    "biome_37": "Badlands",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

#Same model as training
def build_model(num_classes: int):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_eval_transform():
    weights = ResNet18_Weights.DEFAULT
    mean = weights.transforms().mean
    std = weights.transforms().std

    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

#3 images per biome
def create_demo_subset():
    if DEMO_DIR.exists():
        shutil.rmtree(DEMO_DIR)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    sampled_files = []

    for folder_name, class_name in CLASS_MAP.items():
        src_folder = DATA_DIR / folder_name
        dst_folder = DEMO_DIR / folder_name
        dst_folder.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(src_folder.glob("*.jpg"))
        image_paths += sorted(src_folder.glob("*.jpeg"))
        image_paths += sorted(src_folder.glob("*.png"))

        if len(image_paths) < KNOWN_IMAGES_PER_CLASS:
            raise RuntimeError(f"Not enough images in {src_folder}")

        chosen = random.sample(image_paths, KNOWN_IMAGES_PER_CLASS)

        for path in chosen:
            dst_path = dst_folder / path.name
            shutil.copy2(path, dst_path)
            sampled_files.append(
                {
                    "path": str(dst_path),
                    "folder_name": folder_name,
                    "true_label": class_name,
                    "is_known_class": True,
                }
            )

    for folder_name, class_name in BADLANDS_MAP.items():
        src_folder = DATA_DIR / folder_name
        if not src_folder.exists():
            continue

        dst_folder = DEMO_DIR / folder_name
        dst_folder.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(src_folder.glob("*.jpg"))
        image_paths += sorted(src_folder.glob("*.jpeg"))
        image_paths += sorted(src_folder.glob("*.png"))

        if len(image_paths) < BADLANDS_IMAGES:
            raise RuntimeError(f"Not enough images in {src_folder}")

        chosen = random.sample(image_paths, BADLANDS_IMAGES)

        for path in chosen:
            dst_path = dst_folder / path.name
            shutil.copy2(path, dst_path)
            sampled_files.append(
                {
                    "path": str(dst_path),
                    "folder_name": folder_name,
                    "true_label": class_name,
                    "is_known_class": False,
                }
            )

    return sampled_files

#Load best_model.pt (best model of 80/20 split)
def load_checkpoint():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    class_names = checkpoint["class_names"]

    model = build_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, class_names


def predict_samples(model, class_names, samples):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    transform = build_eval_transform()

    results = []

    with torch.no_grad():
        for sample in samples:
            image = Image.open(sample["path"]).convert("RGB")
            input_tensor = transform(image).unsqueeze(0).to(device)

            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_idx = outputs.argmax(dim=1).item()
            confidence = probs[0, pred_idx].item()

            results.append(
                {
                    "path": sample["path"],
                    "folder_name": sample["folder_name"],
                    "true_label": sample["true_label"],
                    "is_known_class": sample["is_known_class"],
                    "predicted_label": class_names[pred_idx],
                    "confidence": confidence,
                }
            )

    return results


def print_summary(results):
    known = [r for r in results if r["is_known_class"]]
    unknown = [r for r in results if not r["is_known_class"]]

    known_correct = sum(r["true_label"] == r["predicted_label"] for r in known)
    known_acc = known_correct / len(known) if known else 0.0

    print("\n=== Demo prediction summary ===")
    print(f"Known-class samples: {len(known)}")
    print(f"Known-class accuracy: {known_acc:.3f}")
    print(f"Badlands samples: {len(unknown)}")

    if unknown:
        pred_counter = Counter(r["predicted_label"] for r in unknown)
        print("Badlands predicted as:")
        for label, count in pred_counter.items():
            print(f"  {label}: {count}")

    print("\nPer-image predictions:")
    for r in results:
        print(
            f"{Path(r['path']).name:25s} | "
            f"true={r['true_label']:14s} | "
            f"pred={r['predicted_label']:14s} | "
            f"conf={r['confidence']:.3f}"
        )


def save_results_json(results):
    payload = {
        "num_images": len(results),
        "results": results,
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_results_figure(results):
    cols = 4
    rows = (len(results) + cols - 1) // cols

    plt.figure(figsize=(16, 4 * rows))

    for i, r in enumerate(results):
        image = Image.open(r["path"]).convert("RGB")

        plt.subplot(rows, cols, i + 1)
        plt.imshow(image)
        plt.axis("off")

        color = "green" if r["true_label"] == r["predicted_label"] else "red"
        if not r["is_known_class"]:
            color = "black"

        plt.title(
            f"True: {r['true_label']}\nPred: {r['predicted_label']} ({r['confidence']:.2f})",
            color=color,
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(RESULTS_FIGURE, dpi=200)
    plt.close()


def main():
    set_seed(SEED)

    print("Creating small demo subset...")
    samples = create_demo_subset()

    print("Loading model...")
    model, class_names = load_checkpoint()

    print("Running inference...")
    results = predict_samples(model, class_names, samples)

    print_summary(results)
    save_results_json(results)
    save_results_figure(results)

    print(f"\nDemo subset created in: {DEMO_DIR}")
    print(f"Prediction json saved to: {RESULTS_JSON}")
    print(f"Prediction figure saved to: {RESULTS_FIGURE}")


if __name__ == "__main__":
    main()