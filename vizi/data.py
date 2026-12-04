"""Image-only PyTorch dataset loading for generated trial manifests."""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


def image_tensor(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    return pixels.reshape(height, width, 3).permute(2, 0, 1).float().div_(255.0)


class ManifestDataset(Dataset):
    """Return only pixels and the presence label; metadata stays outside the model."""

    def __init__(self, manifest_path):
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        with self.manifest_path.open(newline="", encoding="utf-8") as file:
            self.records = list(csv.DictReader(file))
        if not self.records:
            raise ValueError(f"No trials found in {self.manifest_path}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = image_tensor(self.root / record["filename"])
        label = torch.tensor(float(record["target_present"]), dtype=torch.float32)
        return image, label
