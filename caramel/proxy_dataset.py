import os
import csv
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class ProxyRetainDataset(Dataset):
    def __init__(self, image_dir, labels_csv, image_size=96):
        self.image_dir = image_dir
        self.samples = []

        with open(labels_csv, "r") as f:
            reader = csv.DictReader(f)

            for row in reader:
                self.samples.append({
                    "filename": row["filename"],
                    "label": int(row["label"]),
                    "prompt": row["prompt"],
                })

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2470, 0.2435, 0.2616),
            ),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        image_path = os.path.join(self.image_dir, item["filename"])

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        label = torch.tensor(item["label"], dtype=torch.long)

        return image, label


def build_proxy_loader(image_dir, labels_csv, batch_size=1, shuffle=False):
    dataset = ProxyRetainDataset(
        image_dir=image_dir,
        labels_csv=labels_csv,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=2,
    )

    return loader
