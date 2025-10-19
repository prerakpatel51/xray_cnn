import torch
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import numpy as np
import json

class XrayDataset(Dataset):
    def __init__(self, image_files, images_dir, transform=None):
        self.images_dir = images_dir
        self.transform = transform
        self.images = [os.path.join(images_dir, img) for img in image_files]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image

def calculate_mean_std(image_files, images_dir, batch_size=32):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    dataset = XrayDataset(image_files, images_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    mean = 0.
    std = 0.
    total_images = 0

    for images in loader:
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images += batch_samples

    mean /= total_images
    std /= total_images

    return mean, std

def get_transforms(mean, std):
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean.tolist(), std=std.tolist())
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean.tolist(), std=std.tolist())
    ])

    return train_transform, val_test_transform

if __name__ == '__main__':
    train_val_list = '/home1/ppatel2025/xray_cnn/dataset/labels/train_val_list.txt'
    images_dir = '/home1/ppatel2025/xray_cnn/dataset/images'

    with open(train_val_list, 'r') as f:
        image_files = [line.strip() for line in f.readlines()]

    print(f"Calculating mean and std from {len(image_files)} images...")
    mean, std = calculate_mean_std(image_files, images_dir)

    print(f"Mean: {mean}")
    print(f"Std: {std}")

    stats = {
        'mean': mean.tolist(),
        'std': std.tolist()
    }

    with open('normalization_stats.json', 'w') as f:
        json.dump(stats, f, indent=4)

    print("Saved normalization stats to normalization_stats.json")
