import pandas as pd
import os
import torch
import json
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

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

    print("Calculating mean and std...")
    for images in loader:
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images += batch_samples

    mean /= total_images
    std /= total_images

    return mean, std

def prepare_multilabel_data():
    labels_csv = '/home1/ppatel2025/xray_cnn/dataset/labels/labels.csv'
    train_val_list = '/home1/ppatel2025/xray_cnn/dataset/labels/train_val_list.txt'
    test_list = '/home1/ppatel2025/xray_cnn/dataset/labels/test_list.txt'

    df = pd.read_csv(labels_csv)

    with open(train_val_list, 'r') as f:
        train_val_files = [line.strip() for line in f.readlines()]

    with open(test_list, 'r') as f:
        test_files = [line.strip() for line in f.readlines()]

    all_findings = set()
    for findings in df['Finding Labels']:
        for finding in findings.split('|'):
            all_findings.add(finding.strip())
    all_findings = sorted(list(all_findings))

    print(f"Found {len(all_findings)} unique findings: {all_findings}")

    def create_multilabel_csv(image_files, output_file):
        filtered_df = df[df['Image Index'].isin(image_files)].copy()

        multilabel_df = pd.DataFrame()
        multilabel_df['Image Index'] = filtered_df['Image Index']

        for finding in all_findings:
            multilabel_df[finding] = filtered_df['Finding Labels'].apply(
                lambda x: 1 if finding in x.split('|') else 0
            )

        multilabel_df.to_csv(output_file, index=False)
        print(f"Created {output_file} with {len(multilabel_df)} images")
        return multilabel_df

    train_val_df = create_multilabel_csv(train_val_files, 'train_val_labels.csv')

    train_files, val_files = train_test_split(
        train_val_files,
        test_size=0.2,
        random_state=42
    )

    train_df = create_multilabel_csv(train_files, 'train_labels.csv')
    val_df = create_multilabel_csv(val_files, 'val_labels.csv')
    test_df = create_multilabel_csv(test_files, 'test_labels.csv')

    print(f"\nDataset split:")
    print(f"Train: {len(train_df)} images")
    print(f"Val: {len(val_df)} images")
    print(f"Test: {len(test_df)} images")
    print(f"Total: {len(train_df) + len(val_df) + len(test_df)} images")

    print(f"\nLabel distribution in training set:")
    for finding in all_findings:
        count = train_df[finding].sum()
        print(f"  {finding}: {count}")

    images_dir = '/home1/ppatel2025/xray_cnn/dataset/images'

    if os.path.exists('normalization_stats.json'):
        print("\nnormalization_stats.json already exists. Skipping calculation.")
        with open('normalization_stats.json', 'r') as f:
            stats = json.load(f)
        print(f"Loaded existing stats - Mean: {stats['mean']}, Std: {stats['std']}")
    else:
        print(f"\nCalculating normalization statistics from {len(train_val_files)} training images...")
        mean, std = calculate_mean_std(train_val_files, images_dir)

        stats = {
            'mean': mean.tolist(),
            'std': std.tolist()
        }

        with open('normalization_stats.json', 'w') as f:
            json.dump(stats, f, indent=4)

        print(f"Mean: {mean}")
        print(f"Std: {std}")
        print("Saved normalization stats to normalization_stats.json")

if __name__ == '__main__':
    prepare_multilabel_data()
