"""
Data Augmentation Transforms for Holographic Images

Advanced augmentation pipeline designed specifically for holographic imagery,
including domain-specific transforms for optical aberrations.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


def get_train_transforms(img_size: int = 224) -> A.Compose:
    """
    Get training augmentation pipeline.

    Includes:
    - Geometric transforms (preserve holographic patterns)
    - Intensity transforms (simulate imaging variations)
    - Holographic-specific transforms (optical aberrations)
    - Normalization (per-channel standardization)

    Args:
        img_size: Target image size for resizing

    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        # Resize to target size
        A.Resize(img_size, img_size),

        # Geometric transforms (preserve holographic patterns)
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.15,
            rotate_limit=15,
            border_mode=0,
            p=0.5
        ),

        # Intensity transforms (simulate imaging variations)
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),

        # Holographic-specific transforms (simulate optical aberrations)
        A.OpticalDistortion(distort_limit=0.1, shift_limit=0.05, p=0.2),
        A.GridDistortion(num_steps=5, distort_limit=0.1, p=0.2),

        # Cutout for regularization
        A.CoarseDropout(
            max_holes=4,
            max_height=int(img_size * 0.1),
            max_width=int(img_size * 0.1),
            min_holes=1,
            fill_value=0,
            p=0.2
        ),

        # Normalization - using ImageNet stats as baseline
        # (since we use pretrained EfficientNet)
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def get_val_transforms(img_size: int = 224) -> A.Compose:
    """
    Get validation/test augmentation pipeline.

    Only includes resize and normalization.

    Args:
        img_size: Target image size for resizing

    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def get_light_train_transforms(img_size: int = 224) -> A.Compose:
    """
    Get lighter training augmentation (for faster iteration).

    Args:
        img_size: Target image size for resizing

    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def get_tta_transforms(img_size: int = 224) -> list:
    """
    Get test-time augmentation transforms.

    Returns a list of transforms for TTA inference.

    Args:
        img_size: Target image size

    Returns:
        List of augmentation pipelines
    """
    base = [
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ]

    transforms = [
        A.Compose(base),  # Original
        A.Compose([A.HorizontalFlip(p=1.0)] + base),  # H-flip
        A.Compose([A.VerticalFlip(p=1.0)] + base),  # V-flip
        A.Compose([A.Rotate(limit=(90, 90), p=1.0)] + base),  # 90 degree
    ]

    return transforms
