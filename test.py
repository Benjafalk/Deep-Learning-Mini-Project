import argparse
import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

"""
This is the test script for the biome classifier. It follows 5 steps:
1: loads the saved model checkpoint
2: loads the exact saved test split from splits.json
3: evaluates the model on the test set
4: saves quantitative results
5: creates qualitative outputs:
-confusion matrix
-prediction examples
-Grad-CAM examples
"""


ImageFile.LOAD_TRUNCATED_IMAGES = True

#Same idea as in training script, but slightly different because here we also return the image path
class BiomeDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")

        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            image_tensor = transforms.ToTensor()(image)

        return image_tensor, sample["label"], sample["path"]

#same as training but change in weights
def build_model(num_classes: int):
    model = models.resnet18(weights=None) #weights = none because we will load our own checkpoint with the pretrained weights and the new final layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

#same as training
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

#reverse the normalization to get back to the original image for visualization purposes (for Grad-CAM and prediction examples)
def denormalize(tensor: torch.Tensor):
    weights = ResNet18_Weights.DEFAULT
    mean = torch.tensor(weights.transforms().mean).view(3, 1, 1)
    std = torch.tensor(weights.transforms().std).view(3, 1, 1)
    image = tensor.cpu() * std + mean
    image = torch.clamp(image, 0, 1)
    return image

#main quantitative evaluation function, follows 4 steps:
#1: set model to evaluation mode, 2: loop over test batches, 3: run forward pass, 4: store true labels, predicted labels, predicted probabilities, and paths
def evaluate(model, loader, device):
    model.eval()

    all_targets = []
    all_preds = []
    all_probs = []
    all_paths = []

    with torch.no_grad(): #No reason to calculate gradients during evaluation, so we wrap the loop in torch.no_grad() to save memory and computation
        for images, targets, paths in loader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images) #the model outputs 7 logits per image
            probs = torch.softmax(outputs, dim=1) #converts raw logits into probabilities.
            preds = outputs.argmax(dim=1) #chooses the class index with the highest score.

            all_targets.extend(targets.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
            all_paths.extend(list(paths))

    return all_targets, all_preds, all_probs, all_paths

#create confusion matrix using sklearn and save it as a heatmap using seaborn
def save_confusion_matrix(y_true, y_pred, class_names, output_path: Path):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

#For each selected sample: 1: load the original image, 2: show it, 3: write true label and predicted label in the title
def save_prediction_examples(
    samples,
    y_true,
    y_pred,
    class_names,
    output_path: Path,
    max_images: int = 12,
):
    n = min(max_images, len(samples))
    cols = 4
    rows = math.ceil(n / cols)

    plt.figure(figsize=(14, 3.5 * rows))

    for i in range(n):
        path = samples[i]["path"]
        image = Image.open(path).convert("RGB")

        plt.subplot(rows, cols, i + 1)
        plt.imshow(image)
        plt.axis("off")

        true_label = class_names[y_true[i]]
        pred_label = class_names[y_pred[i]]
        color = "green" if y_true[i] == y_pred[i] else "red" #green = correct, red = incorrect
        plt.title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

#grad-CAM explains which image regions influenced the model’s prediction
#Works by having 2 hooks:
#1: forward hook to save the activations of the target layer during the forward pass
#2: backward hook to save the gradients of the target layer during the backward pass
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(self._save_activations)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input_, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    #generates the grad-cam heatmap
    def generate(self, input_tensor, class_idx=None): 
        self.model.zero_grad()

        output = self.model(input_tensor) #forward pass to get the output logits for the input image
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        score = output[:, class_idx] #backpropagate the score of the predicted class to get the gradients 
        score.backward()

        gradients = self.gradients
        activations = self.activations

        weights = gradients.mean(dim=(2, 3), keepdim=True) #average gradients spatially, one weight per feature map channel. So each channel gets an importance score
        cam = (weights * activations).sum(dim=1, keepdim=True) #combine feature map into one heatmap
        cam = torch.relu(cam) #only positive contributions

        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam, class_idx

    def remove_hooks(self):
        self.forward_handle.remove()
        self.backward_handle.remove()

#overlay heatmap on image
def overlay_heatmap_on_image(pil_image: Image.Image, cam: np.ndarray):
    image = np.array(pil_image)
    heatmap = cv2.resize(cam, (image.shape[1], image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)
    return overlay

#saves the gradcam for a subset of samples
def save_gradcam_examples(model, samples, class_names, transform, device, output_path: Path, max_images: int = 6):
    gradcam = GradCAM(model, model.layer4[-1].conv2)

    n = min(max_images, len(samples))
    cols = 3
    rows = math.ceil(n / cols)

    plt.figure(figsize=(14, 4.5 * rows))

    for i in range(n):
        sample = samples[i]
        pil_image = Image.open(sample["path"]).convert("RGB")
        input_tensor = transform(pil_image).unsqueeze(0).to(device)

        cam, pred_idx = gradcam.generate(input_tensor)
        overlay = overlay_heatmap_on_image(pil_image, cam)

        plt.subplot(rows, cols, i + 1)
        plt.imshow(overlay)
        plt.axis("off")
        plt.title(
            f"True: {class_names[sample['label']]}\nPred: {class_names[pred_idx]}",
            fontsize=10,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    gradcam.remove_hooks()

#same as training script, but with change in loading checkpoint (learned weights) and manifest (exact test split and class names)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="test_outputs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    class_names = manifest["class_names"]
    test_samples = manifest["test_samples"]

    transform = build_eval_transform()
    dataset = BiomeDataset(test_samples, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(num_classes=len(class_names)).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    #run evaluation loop to get true labels, predicted labels, predicted probabilities, and paths for all test samples
    y_true, y_pred, y_prob, all_paths = evaluate(model, loader, device)

    acc = accuracy_score(y_true, y_pred) #overall accuracy
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

    save_confusion_matrix(y_true, y_pred, class_names, output_dir / "confusion_matrix.png")
    save_prediction_examples(test_samples, y_true, y_pred, class_names, output_dir / "prediction_examples.png")
    save_gradcam_examples(model, test_samples, class_names, transform, device, output_dir / "gradcam_examples.png")

    results = {
        "checkpoint": str(checkpoint_path.resolve()),
        "num_test_samples": len(test_samples),
        "accuracy": acc,
        "classification_report": report,
    }

    with open(output_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Test accuracy: {acc:.4f}")
    print(f"Saved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()