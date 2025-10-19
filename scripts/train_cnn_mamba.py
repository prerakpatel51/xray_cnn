import argparse
import csv
import json
import math
import os
from typing import Dict, Type

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from mamba_ssm import Mamba
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

SIGMOID_THRESHOLD = 0.5
EPS = 1e-8


class XrayMultiLabelDataset(Dataset):
    def __init__(self, labels_file: str, transform=None):
        self.transform = transform
        self.data = pd.read_csv(labels_file)
        self.num_classes = len(self.data.columns) - 1
        self.images_dir = '/home1/ppatel2025/xray_cnn/dataset/images'

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        img_name = self.data.iloc[idx, 0]
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')

        labels = self.data.iloc[idx, 1:].values.astype('float32')
        labels = torch.tensor(labels)

        if self.transform:
            image = self.transform(image)

        return image, labels


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet34(nn.Module):
    def __init__(self, block: Type[nn.Module] = BasicBlock):
        super().__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, 3, stride=1)
        self.layer2 = self._make_layer(block, 128, 4, stride=2)
        self.layer3 = self._make_layer(block, 256, 6, stride=2)
        self.layer4 = self._make_layer(block, 512, 3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def _make_layer(self, block: Type[nn.Module], out_channels: int, num_blocks: int, stride: int):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride_value in strides:
            layers.append(block(self.in_channels, out_channels, stride_value))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


class ResNet34MambaFromScratch(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.resnet = ResNet34()
        in_features = 512 * BasicBlock.expansion

        self.norm1 = nn.LayerNorm(in_features)
        self.norm2 = nn.LayerNorm(in_features)
        self.mamba1 = Mamba(d_model=in_features, d_state=16, d_conv=4, expand=2)
        self.mamba2 = Mamba(d_model=in_features, d_state=16, d_conv=4, expand=2)
        self.residual_scale = 0.5
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnet(x)
        x = x.unsqueeze(1)

        residual = x
        x = self.norm1(x)
        x = self.mamba1(x)
        x = residual + self.residual_scale * x

        residual = x
        x = self.norm2(x)
        x = self.mamba2(x)
        x = residual + self.residual_scale * x

        x = x.squeeze(1)
        x = self.fc(x)
        return x


def ensure_finite(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Non-finite values detected in {name}")


def init_metric_accumulators(num_classes: int, device: torch.device) -> Dict[str, torch.Tensor]:
    zeros = torch.zeros(num_classes, device=device)
    return {
        "tp": zeros.clone(),
        "fp": zeros.clone(),
        "fn": zeros.clone(),
    }


def update_metric_accumulators(metrics: Dict[str, torch.Tensor], preds: torch.Tensor, targets: torch.Tensor) -> None:
    preds = preds.float()
    targets = targets.float()
    metrics["tp"] += (preds * targets).sum(dim=0)
    metrics["fp"] += (preds * (1 - targets)).sum(dim=0)
    metrics["fn"] += ((1 - preds) * targets).sum(dim=0)


def compute_macro_f1(metrics: Dict[str, torch.Tensor]) -> float:
    tp = metrics["tp"].cpu()
    fp = metrics["fp"].cpu()
    fn = metrics["fn"].cpu()

    precision = tp / (tp + fp + EPS)
    recall = tp / (tp + fn + EPS)
    f1 = 2 * precision * recall / (precision + recall + EPS)
    f1 = torch.nan_to_num(f1, nan=0.0)
    return f1.mean().item()


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    target = model.module if isinstance(model, nn.DataParallel) else model
    for param in target.resnet.parameters():
        param.requires_grad = trainable


def apply_lr_schedule(
    optimizer: optim.Optimizer,
    base_lr: float,
    epoch_idx: int,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_scale: float,
) -> float:
    total_epochs = max(1, total_epochs)
    warmup_epochs = max(0, min(warmup_epochs, total_epochs - 1))

    if warmup_epochs > 0 and epoch_idx < warmup_epochs:
        scale = (epoch_idx + 1) / warmup_epochs
    else:
        remaining = max(1, total_epochs - warmup_epochs)
        progress = (epoch_idx - warmup_epochs) / remaining
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        scale = min_lr_scale + (1.0 - min_lr_scale) * cosine

    scale = max(scale, min_lr_scale)
    for param_group in optimizer.param_groups:
        param_group["lr"] = base_lr * scale
    return optimizer.param_groups[0]["lr"]


def train_epoch(model, dataloader, criterion, optimizer, device, num_classes: int, clip_norm: float):
    model.train()
    running_loss = 0.0
    metrics = init_metric_accumulators(num_classes, device)

    for images, labels in tqdm(dataloader, desc="Training"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        ensure_finite(outputs, "training outputs")

        loss = criterion(outputs, labels)
        ensure_finite(loss, "training loss")
        loss.backward()

        if clip_norm is not None and clip_norm > 0.0:
            grad_norm = clip_grad_norm_(model.parameters(), clip_norm)
            if not math.isfinite(grad_norm):
                raise FloatingPointError("Non-finite gradient norm encountered during training")

        optimizer.step()

        running_loss += loss.item()
        probs = torch.sigmoid(outputs)
        ensure_finite(probs, "training probabilities")
        preds = (probs > SIGMOID_THRESHOLD).float()
        update_metric_accumulators(metrics, preds, labels)

    epoch_loss = running_loss / len(dataloader)
    epoch_macro_f1 = compute_macro_f1(metrics)
    return epoch_loss, epoch_macro_f1


def validate(model, dataloader, criterion, device, num_classes: int):
    model.eval()
    running_loss = 0.0
    metrics = init_metric_accumulators(num_classes, device)

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            ensure_finite(outputs, "validation outputs")

            loss = criterion(outputs, labels)
            ensure_finite(loss, "validation loss")

            running_loss += loss.item()
            probs = torch.sigmoid(outputs)
            ensure_finite(probs, "validation probabilities")
            preds = (probs > SIGMOID_THRESHOLD).float()
            update_metric_accumulators(metrics, preds, labels)

    epoch_loss = running_loss / len(dataloader)
    epoch_macro_f1 = compute_macro_f1(metrics)
    return epoch_loss, epoch_macro_f1


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open('../configs/normalization_stats.json', 'r') as f:
        stats = json.load(f)
    mean = stats['mean']
    std = stats['std']

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_dataset = XrayMultiLabelDataset(args.train_labels, train_transform)
    val_dataset = XrayMultiLabelDataset(args.val_labels, val_transform)
    test_dataset = XrayMultiLabelDataset(args.test_labels, val_transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    num_classes = train_dataset.num_classes
    model = ResNet34MambaFromScratch(num_classes)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    base_lr = args.lr

    start_epoch = 0

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    csv_path = os.path.join(args.checkpoint_dir, 'losses.csv')

    if args.resume and os.path.isfile(args.resume):
        print(f"Loading checkpoint {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        start_epoch = checkpoint.get('epoch', -1) + 1
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Resumed from epoch {start_epoch}")

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_macro_f1', 'val_loss', 'val_macro_f1'])

    if args.freeze_epochs > 0:
        print(f"Freezing ResNet backbone for first {args.freeze_epochs} epoch(s)")
        set_backbone_trainable(model, False)

    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        current_lr = apply_lr_schedule(
            optimizer=optimizer,
            base_lr=base_lr,
            epoch_idx=epoch,
            total_epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            min_lr_scale=args.min_lr_scale,
        )
        print(f"Current learning rate: {current_lr:.2e}")

        train_loss, train_macro_f1 = train_epoch(
            model, train_loader, criterion, optimizer, device, num_classes, args.clip_grad
        )
        val_loss, val_macro_f1 = validate(model, val_loader, criterion, device, num_classes)

        print(f"Train Loss: {train_loss:.4f}, Train Macro F1: {train_macro_f1:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Macro F1: {val_macro_f1:.4f}")

        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, train_loss, train_macro_f1, val_loss, val_macro_f1])

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_macro_f1': train_macro_f1,
            'val_macro_f1': val_macro_f1,
        }
        checkpoint_path = os.path.join(args.checkpoint_dir, f'checkpoint_epoch_{epoch + 1}.pth')
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")

        if args.freeze_epochs > 0 and (epoch + 1) == args.freeze_epochs:
            set_backbone_trainable(model, True)
            print("ResNet backbone unfrozen; all layers now trainable")

    print("\nEvaluating on test set...")
    test_loss, test_macro_f1 = validate(model, test_loader, criterion, device, num_classes)
    print(f"Test Loss: {test_loss:.4f}, Test Macro F1: {test_macro_f1:.4f}")

    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['test', test_loss, test_macro_f1, '', ''])

    final_model_path = os.path.join(args.checkpoint_dir, 'final_model.pth')
    torch.save(model.state_dict(), final_model_path)
    print(f"Saved final model to {final_model_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_labels', type=str, default='../data/train_labels.csv')
    parser.add_argument('--val_labels', type=str, default='../data/val_labels.csv')
    parser.add_argument('--test_labels', type=str, default='../data/test_labels.csv')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--warmup_epochs', type=int, default=3)
    parser.add_argument('--min_lr_scale', type=float, default=0.1)
    parser.add_argument('--clip_grad', type=float, default=1.0)
    parser.add_argument('--freeze_epochs', type=int, default=0)
    parser.add_argument('--checkpoint_dir', type=str, default='../checkpoint_cnn_mamba')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()
    main(args)
