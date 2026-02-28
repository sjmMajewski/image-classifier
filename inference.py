import argparse

import torch
from PIL import Image

from models import CNN, ViT
from utils import CIFAR10_CLASSES, get_inference_transform, get_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10 inference")
    parser.add_argument("--model", choices=["cnn", "vit"], required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, help="Path to an image file")
    parser.add_argument(
        "--eval", action="store_true", help="Evaluate on the CIFAR-10 test set"
    )
    return parser.parse_args()


def load_model(name, checkpoint_path, device):
    model = CNN() if name == "cnn" else ViT()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model


def predict_image(model, image_path, device):
    transform = get_inference_transform()
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        confidence, pred_idx = probs.max(dim=1)

    label = CIFAR10_CLASSES[pred_idx.item()]
    print(f"Prediction: {label} ({confidence.item():.2%})")

    top5 = probs.topk(5, dim=1)
    print("Top-5:")
    for prob, idx in zip(top5.values[0], top5.indices[0]):
        print(f"  {CIFAR10_CLASSES[idx.item()]:>12s}: {prob.item():.2%}")


@torch.no_grad()
def evaluate_test_set(model, device):
    _, test_loader = get_dataloaders(batch_size=256)
    correct = total = 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    print(f"Test accuracy: {correct/total:.4f} ({correct}/{total})")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, args.checkpoint, device)

    if args.image:
        predict_image(model, args.image, device)
    elif args.eval:
        evaluate_test_set(model, device)
    else:
        print("Provide --image <path> or --eval to run inference.")


if __name__ == "__main__":
    main()
