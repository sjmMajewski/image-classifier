# Image Classifier

PyTorch CNN and Vision Transformer models for CIFAR-10 classification.

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
# Train CNN
python train.py --model cnn --epochs 20

# Train ViT
python train.py --model vit --epochs 20
```

Options: `--lr`, `--batch-size`, `--save-dir`

## Inference

```bash
# Predict on a single image
python inference.py --model cnn --checkpoint checkpoints/cnn_best.pth --image photo.png

# Evaluate on CIFAR-10 test set
python inference.py --model cnn --checkpoint checkpoints/cnn_best.pth --eval
```
