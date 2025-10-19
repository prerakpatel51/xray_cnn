import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import os
import json
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score
from mamba_ssm import Mamba

class XrayMultiLabelDataset(Dataset):
    def __init__(self, labels_file, transform=None):
        self.transform = transform
        self.data = pd.read_csv(labels_file)
        self.num_classes = len(self.data.columns) - 1
        self.class_names = self.data.columns[1:].tolist()
        self.images_dir = '/home1/ppatel2025/xray_cnn/dataset/images'

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = self.data.iloc[idx, 0]
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert('RGB')

        labels = self.data.iloc[idx, 1:].values.astype('float32')
        labels = torch.tensor(labels)

        if self.transform:
            image = self.transform(image)

        return image, labels, img_path

class ResNet34CNN(nn.Module):
    def __init__(self, num_classes):
        super(ResNet34CNN, self).__init__()
        self.resnet = models.resnet34(pretrained=False)
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.resnet(x)

class ResNet34Mamba(nn.Module):
    def __init__(self, num_classes):
        super(ResNet34Mamba, self).__init__()
        self.resnet = models.resnet34(pretrained=False)
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()

        self.mamba1 = Mamba(d_model=in_features, d_state=16, d_conv=4, expand=2)
        self.mamba2 = Mamba(d_model=in_features, d_state=16, d_conv=4, expand=2)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = self.resnet(x)
        x = x.unsqueeze(1)
        x = self.mamba1(x)
        x = self.mamba2(x)
        x = x.squeeze(1)
        x = self.fc(x)
        return x

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1):
        super(Bottleneck, self).__init__()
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

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class ResNet34(nn.Module):
    def __init__(self):
        super(ResNet34, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(BasicBlock, 64, 3, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 4, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 6, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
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
    def __init__(self, num_classes):
        super(ResNet34MambaFromScratch, self).__init__()
        self.resnet = ResNet34()
        in_features = 512 * BasicBlock.expansion

        self.mamba1 = Mamba(d_model=in_features, d_state=16, d_conv=4, expand=2)
        self.mamba2 = Mamba(d_model=in_features, d_state=16, d_conv=4, expand=2)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = self.resnet(x)
        x = x.unsqueeze(1)
        x = self.mamba1(x)
        x = self.mamba2(x)
        x = x.squeeze(1)
        x = self.fc(x)
        return x

def load_model(model_type, checkpoint_path, num_classes, device):
    if model_type == 'cnn':
        model = ResNet34CNN(num_classes)
    elif model_type == 'pretrained_cnn_mamba':
        model = ResNet34Mamba(num_classes)
    elif model_type == 'cnn_mamba':
        model = ResNet34MambaFromScratch(num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    if list(state_dict.keys())[0].startswith('module.'):
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:]
            new_state_dict[name] = v
        state_dict = new_state_dict

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model

def get_predictions(model, dataloader, device):
    all_preds = []
    all_labels = []
    all_paths = []

    with torch.no_grad():
        for images, labels, paths in dataloader:
            images = images.to(device)
            outputs = model(images)
            preds = (torch.sigmoid(outputs) > 0.5).float().cpu().numpy()

            all_preds.append(preds)
            all_labels.append(labels.numpy())
            all_paths.extend(paths)

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    return all_preds, all_labels, all_paths

def visualize_samples(models, model_names, dataloader, device, class_names, num_samples=5):
    images_batch, labels_batch, paths_batch = next(iter(dataloader))
    num_samples = min(num_samples, len(images_batch))

    for idx in range(num_samples):
        img = images_batch[idx]
        true_labels = labels_batch[idx].numpy()
        img_path = paths_batch[idx]

        fig, axes = plt.subplots(1, len(models) + 1, figsize=(5 * (len(models) + 1), 5))

        img_display = img.permute(1, 2, 0).numpy()
        img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min())

        axes[0].imshow(img_display)
        axes[0].set_title('Input Image')
        axes[0].axis('off')

        true_class_str = '\n'.join([class_names[i] for i, val in enumerate(true_labels) if val == 1])
        axes[0].text(0, -20, f'True:\n{true_class_str}', fontsize=9)

        for i, (model, model_name) in enumerate(zip(models, model_names)):
            with torch.no_grad():
                output = model(img.unsqueeze(0).to(device))
                pred = (torch.sigmoid(output) > 0.5).float().cpu().numpy()[0]

            pred_class_str = '\n'.join([class_names[j] for j, val in enumerate(pred) if val == 1])

            axes[i + 1].imshow(img_display)
            axes[i + 1].set_title(f'{model_name}')
            axes[i + 1].axis('off')
            axes[i + 1].text(0, -20, f'Pred:\n{pred_class_str}', fontsize=9)

        plt.tight_layout()
        plt.savefig(f'visualization_sample_{idx + 1}.png', bbox_inches='tight', dpi=150)
        plt.close()

    print(f"Saved {num_samples} sample visualizations")

def plot_confusion_matrices(all_preds_dict, all_labels, class_names, model_names):
    num_models = len(model_names)
    fig, axes = plt.subplots(1, num_models, figsize=(6 * num_models, 5))

    if num_models == 1:
        axes = [axes]

    for idx, model_name in enumerate(model_names):
        preds = all_preds_dict[model_name]

        cm = np.zeros((len(class_names), len(class_names)))
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                cm[i, j] = np.sum((all_labels[:, i] == 1) & (preds[:, j] == 1))

        sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', xticklabels=class_names,
                    yticklabels=class_names, ax=axes[idx])
        axes[idx].set_title(f'{model_name} Confusion Matrix')
        axes[idx].set_ylabel('True')
        axes[idx].set_xlabel('Predicted')

    plt.tight_layout()
    plt.savefig('confusion_matrices.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("Saved confusion matrices")

def print_accuracies(all_preds_dict, all_labels, model_names):
    print("\nModel Accuracies:")
    print("-" * 40)

    for model_name in model_names:
        preds = all_preds_dict[model_name]
        acc = accuracy_score(all_labels.flatten(), preds.flatten())
        print(f"{model_name}: {acc:.4f}")

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open('../configs/normalization_stats.json', 'r') as f:
        stats = json.load(f)
    mean = stats['mean']
    std = stats['std']

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    dataset = XrayMultiLabelDataset(args.test_labels, transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    num_classes = dataset.num_classes
    class_names = dataset.class_names

    models = []
    model_names = []
    all_preds_dict = {}

    if args.cnn_checkpoint:
        print("Loading CNN model...")
        model = load_model('cnn', args.cnn_checkpoint, num_classes, device)
        models.append(model)
        model_names.append('CNN')

        preds, labels, paths = get_predictions(model, dataloader, device)
        all_preds_dict['CNN'] = preds

    if args.pretrained_cnn_mamba_checkpoint:
        print("Loading Pretrained CNN + Mamba model...")
        model = load_model('pretrained_cnn_mamba', args.pretrained_cnn_mamba_checkpoint, num_classes, device)
        models.append(model)
        model_names.append('Pretrained CNN + Mamba')

        preds, labels, paths = get_predictions(model, dataloader, device)
        all_preds_dict['Pretrained CNN + Mamba'] = preds

    if args.cnn_mamba_checkpoint:
        print("Loading CNN + Mamba (from scratch) model...")
        model = load_model('cnn_mamba', args.cnn_mamba_checkpoint, num_classes, device)
        models.append(model)
        model_names.append('CNN + Mamba (scratch)')

        preds, labels, paths = get_predictions(model, dataloader, device)
        all_preds_dict['CNN + Mamba (scratch)'] = preds

    if not models:
        print("No model checkpoints provided!")
        return

    print("\nVisualizing sample predictions...")
    visualize_samples(models, model_names, dataloader, device, class_names, num_samples=5)

    print("\nGenerating confusion matrices...")
    plot_confusion_matrices(all_preds_dict, labels, class_names, model_names)

    print_accuracies(all_preds_dict, labels, model_names)

    print("\nVisualization complete!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_labels', type=str, default='../data/test_labels.csv')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--cnn_checkpoint', type=str, default=None)
    parser.add_argument('--pretrained_cnn_mamba_checkpoint', type=str, default=None)
    parser.add_argument('--cnn_mamba_checkpoint', type=str, default=None)
    args = parser.parse_args()
    main(args)
