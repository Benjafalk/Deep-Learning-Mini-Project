import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from PIL import ImageFile
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

"""
This is the training script for the biome classifier. It follows 6 steps:
1: defines the biome classes
2: reads all image files from data/
3: splits them into train/validation/test
4: builds datasets, dataloaders, and the ResNet-18 model
5: trains the model epoch by epoch
6: saves checkpoints, plots, and metrics
"""

ImageFile.LOAD_TRUNCATED_IMAGES = True


CLASS_MAP = {
    "biome_1": "Plains",
    "biome_2": "Desert",
    "biome_3": "Mountains",
    "biome_4": "Forest",
    "biome_5": "Taiga",
    "biome_12": "Snowy Tundra",
    "biome_35": "Savanna",
}

#Random initialization for reproducibility
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

#Get images
def gather_samples(data_dir: Path):
    class_names = [CLASS_MAP[k] for k in CLASS_MAP]
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    samples = []
    for folder_name, class_name in CLASS_MAP.items():
        folder = data_dir / folder_name
        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")

        image_paths = sorted(folder.glob("*.jpg"))
        image_paths += sorted(folder.glob("*.jpeg"))
        image_paths += sorted(folder.glob("*.png"))

        if not image_paths:
            raise RuntimeError(f"No images found in {folder}")

        for path in image_paths:
            samples.append(
                {
                    "path": str(path.resolve()),
                    "class_name": class_name,
                    "label": class_to_idx[class_name],
                    "source_folder": folder_name,
                }
            )

    return samples, class_names, class_to_idx

#Split data into train, val, test
def split_data(samples, test_size: float, val_size: float, seed: int):
    labels = [s["label"] for s in samples]

    train_val_samples, test_samples = train_test_split(
        samples,
        test_size=test_size,
        random_state=seed,
        stratify=labels,   #This ensures that the class distribution is preserved in each split
    )

    train_val_labels = [s["label"] for s in train_val_samples]
    val_relative_size = val_size / (1.0 - test_size)

    train_samples, val_samples = train_test_split(
        train_val_samples,
        test_size=val_relative_size,
        random_state=seed,
        stratify=train_val_labels,
    )

    return train_samples, val_samples, test_samples

#Main class for dataset
class BiomeDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    #apply transforms to Images to Pillow format 
    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = plt.imread(sample["path"])
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        pil_image = transforms.functional.to_pil_image(image)
        if self.transform is not None:
            image_tensor = self.transform(pil_image)
        else:
            image_tensor = transforms.ToTensor()(pil_image)

        label = sample["label"]
        return image_tensor, label

#Resize to fit Resnet, 224x224 and normalize using the mean and std of the pretrained ResNet-18 weights, transform to Tensor format
def build_transforms():
    weights = ResNet18_Weights.DEFAULT
    mean = weights.transforms().mean
    std = weights.transforms().std

    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    return train_transform, eval_transform

#Load Resnet18 with pretrained weights and modify final layer for 7 classes
def build_model(num_classes: int):
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes) #replace the last fully connected layer with a new one for 7 classes
    return model

#Count trainable parameters in the model 
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

#Count FLOPs and MACs
def estimate_flops():
    try:
        from ptflops import get_model_complexity_info

        model = build_model(num_classes=7)
        macs, params = get_model_complexity_info(
            model,
            (3, 224, 224),
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False,
        )
        # Common rule of thumb: FLOPs ~ 2 * MACs
        flops = macs * 2
        return {
            "macs": int(macs),
            "flops": int(flops),
            "params": int(params),
        }
    except Exception:
        return None

#One full pass through either training or validation
def run_one_epoch(model, loader, criterion, optimizer, device, train: bool, epoch: int = 0, total_epochs: int = 0):
    if train:
        model.train()
        desc = f"Epoch {epoch}/{total_epochs} [train]"
    else:
        model.eval()
        desc = f"Epoch {epoch}/{total_epochs} [val]"

    running_loss = 0.0
    all_targets = []
    all_preds = []

    progress = tqdm(loader, desc=desc, leave=False)

    for images, targets in progress:   #1: move data to CPU/GPU, 2: forward pass, 3: compute loss, 4: backward pass and optimization (if training) and zero old gradients
        images = images.to(device)     # 5: update metrics and progress bar
        targets = targets.to(device)

        with torch.set_grad_enabled(train):
            outputs = model(images)
            loss = criterion(outputs, targets)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)  #choose the class with the highest score as the predicted class

        all_targets.extend(targets.detach().cpu().numpy().tolist())
        all_preds.extend(preds.detach().cpu().numpy().tolist())

        current_loss = running_loss / max(len(all_targets), 1)
        current_acc = accuracy_score(all_targets, all_preds)
        progress.set_postfix(loss=f"{current_loss:.4f}", acc=f"{current_acc:.4f}")

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_targets, all_preds)

    return epoch_loss, epoch_acc

#Save the manifest in json
def save_manifest(output_dir: Path, train_samples, val_samples, test_samples, class_names, args):
    manifest = {
        "class_names": class_names,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "test_samples": test_samples,
        "settings": {
            "test_size": args.test_size,
            "val_size": args.val_size,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "seed": args.seed,
            "image_size": [224, 224],
            "optimizer": "AdamW",
            "scheduler": "StepLR",
            "loss": "CrossEntropyLoss",
            "fine_tuning": "all_layers",
        },
    }

    with open(output_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

#plot of train and validation loss and accuracy curves over epochs
def plot_training_curves(history, output_dir: Path):
    epochs = list(range(1, len(history["train_loss"]) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=200)
    plt.close()

#main argparser
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--step-size", type=int, default=7)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.2, choices=[0.1, 0.2])
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Gathering samples...")
    samples, class_names, _ = gather_samples(data_dir)
    train_samples, val_samples, test_samples = split_data(
        samples=samples,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
    )

    print("Building datasets...")
    train_transform, eval_transform = build_transforms()

    train_dataset = BiomeDataset(train_samples, transform=train_transform)
    val_dataset = BiomeDataset(val_samples, transform=eval_transform)

    print("Building dataloaders...")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print("Building model...")
    model = build_model(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "learning_rate": [],
    }

    best_val_acc = -math.inf
    best_epoch = -1

    print("Starting training...")
    for epoch in range(args.epochs):
        train_loss, train_acc = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            train=True,
            epoch=epoch + 1,
            total_epochs=args.epochs,
        )

        val_loss, val_acc = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            train=False,
            epoch=epoch + 1,
            total_epochs=args.epochs,
        )

        #Update history
        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["learning_rate"].append(current_lr)

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | lr={current_lr:.6f}"
        )

        #save best model based on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "epoch": best_epoch,
                    "val_acc": best_val_acc,
                },
                output_dir / "best_model.pt",
            )

        scheduler.step()

    #also save last model
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "epoch": args.epochs,
            "val_acc": history["val_acc"][-1],
        },
        output_dir / "last_model.pt",
    )

    save_manifest(output_dir, train_samples, val_samples, test_samples, class_names, args)
    plot_training_curves(history, output_dir)

    metrics = {
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_acc,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_train_accuracy": history["train_acc"][-1],
        "final_val_accuracy": history["val_acc"][-1],
        "num_train_samples": len(train_samples),
        "num_val_samples": len(val_samples),
        "num_test_samples": len(test_samples),
        "class_distribution_train": dict(Counter([s["class_name"] for s in train_samples])),
        "class_distribution_val": dict(Counter([s["class_name"] for s in val_samples])),
        "class_distribution_test": dict(Counter([s["class_name"] for s in test_samples])),
        "trainable_parameters": count_parameters(model),
    }

    flops_info = estimate_flops()
    if flops_info is not None:
        metrics["model_complexity"] = flops_info

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nDone. Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()