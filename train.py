import argparse
import os

import torch
import torch.nn as nn
from tqdm import tqdm

from models import CNN, ViT
from utils import get_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description="Train CNN or ViT on CIFAR-10")
    parser.add_argument("--model", choices=["cnn", "vit"], required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    return parser.parse_args()


def build_model(name, device):
    if name == "cnn":
        model = CNN()
    else:
        model = ViT()
    return model.to(device)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders(batch_size=args.batch_size)
    model = build_model(args.model, device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model.upper()} | Parameters: {param_count:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(args.save_dir, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.4f}")

        train_acc = correct / total
        test_acc = evaluate(model, test_loader, device)
        avg_loss = running_loss / total

        print(
            f"Epoch {epoch}: loss={avg_loss:.4f} "
            f"train_acc={train_acc:.4f} test_acc={test_acc:.4f}"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            path = os.path.join(args.save_dir, f"{args.model}_best.pth")
            torch.save(model.state_dict(), path)
            print(f"  Saved best model ({test_acc:.4f}) -> {path}")

    print(f"Training complete. Best test accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    train(parse_args())
