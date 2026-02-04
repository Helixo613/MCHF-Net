"""
Holographic Triplet Dataset for Microplastic Detection

Loads triplets of (Amplitude, Phase, Reconstructed) holographic images
with synchronized augmentation across all three channels.
"""

import os
import numpy as np
import pandas as pd
import cv2
from torch.utils.data import Dataset
from typing import Optional, Callable, Tuple
import torch


class HolographicTripletDataset(Dataset):
    """
    Dataset class for loading holographic image triplets.

    Each sample consists of three grayscale images:
    - Amplitude (_A.bmp): Intensity information, particle boundaries
    - Phase (_P.bmp): Depth/refractive index, material properties
    - Reconstructed (_R.bmp): Combined spatial information

    Args:
        csv_path: Path to CSV file with columns [id, label]
        img_dir: Directory containing the .bmp images
        transform: Optional transform to apply to the triplet
        has_header: Whether the CSV has a header row
    """

    def __init__(
        self,
        csv_path: str,
        img_dir: str,
        transform: Optional[Callable] = None,
        has_header: bool = False
    ):
        self.img_dir = img_dir
        self.transform = transform

        # Load labels
        if has_header:
            self.labels = pd.read_csv(csv_path)
            self.labels.columns = ['id', 'label']
        else:
            self.labels = pd.read_csv(csv_path, names=['id', 'label'], header=None)

        # Validate that images exist for each sample
        self._validate_samples()

    def _validate_samples(self) -> None:
        """Check that all required images exist."""
        missing = []
        for idx in range(min(10, len(self.labels))):  # Check first 10 samples
            sample_id = self.labels.iloc[idx]['id']
            for suffix in ['_A.bmp', '_P.bmp', '_R.bmp']:
                img_path = os.path.join(self.img_dir, f"{sample_id}{suffix}")
                if not os.path.exists(img_path):
                    missing.append(img_path)

        if missing:
            raise FileNotFoundError(f"Missing images: {missing[:5]}...")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample_id = self.labels.iloc[idx]['id']
        label = int(self.labels.iloc[idx]['label'])

        # Load all 3 channels as grayscale
        amp_path = os.path.join(self.img_dir, f"{sample_id}_A.bmp")
        phase_path = os.path.join(self.img_dir, f"{sample_id}_P.bmp")
        recon_path = os.path.join(self.img_dir, f"{sample_id}_R.bmp")

        amp_img = cv2.imread(amp_path, cv2.IMREAD_GRAYSCALE)
        phase_img = cv2.imread(phase_path, cv2.IMREAD_GRAYSCALE)
        recon_img = cv2.imread(recon_path, cv2.IMREAD_GRAYSCALE)

        if amp_img is None or phase_img is None or recon_img is None:
            raise ValueError(f"Failed to load images for sample {sample_id}")

        # Stack into [H, W, 3] for albumentations compatibility
        triplet = np.stack([amp_img, phase_img, recon_img], axis=-1)

        if self.transform:
            transformed = self.transform(image=triplet)
            triplet = transformed['image']
        else:
            # Default: normalize to [0, 1] and convert to tensor [3, H, W]
            triplet = triplet.astype(np.float32) / 255.0
            triplet = torch.from_numpy(triplet).permute(2, 0, 1)

        return triplet, label

    def get_sample_id(self, idx: int) -> str:
        """Get the sample ID for a given index."""
        return self.labels.iloc[idx]['id']

    def get_class_distribution(self) -> dict:
        """Return the distribution of classes in the dataset."""
        return self.labels['label'].value_counts().to_dict()


def create_fold_datasets(
    fold: int,
    data_root: str,
    img_dir: str,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None
) -> Tuple[HolographicTripletDataset, HolographicTripletDataset]:
    """
    Create train and validation datasets for a specific fold.

    Args:
        fold: Fold number (0-4)
        data_root: Root directory containing staticFolding/GT/
        img_dir: Directory containing images
        train_transform: Transform for training data
        val_transform: Transform for validation data

    Returns:
        Tuple of (train_dataset, val_dataset)
    """
    fold_dir = os.path.join(data_root, 'staticFolding', 'GT')

    train_csv = os.path.join(fold_dir, f'train_{fold}.csv')
    test_csv = os.path.join(fold_dir, f'test_{fold}.csv')

    train_dataset = HolographicTripletDataset(
        csv_path=train_csv,
        img_dir=img_dir,
        transform=train_transform,
        has_header=False
    )

    val_dataset = HolographicTripletDataset(
        csv_path=test_csv,
        img_dir=img_dir,
        transform=val_transform,
        has_header=False
    )

    return train_dataset, val_dataset
