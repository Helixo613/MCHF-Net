#!/usr/bin/env python3
"""
Test Script to Verify Setup

Tests data loading, model forward pass, and training loop components.
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np


def test_imports():
    """Test all required imports."""
    print("Testing imports...")
    try:
        import torch
        import timm
        import albumentations
        import pandas
        import cv2
        import sklearn
        import matplotlib
        import yaml
        print("  All imports successful!")
        return True
    except ImportError as e:
        print(f"  Import error: {e}")
        return False


def test_data_loading():
    """Test dataset loading."""
    print("\nTesting data loading...")
    try:
        from data.dataset import HolographicTripletDataset, create_fold_datasets
        from data.transforms import get_train_transforms, get_val_transforms

        data_root = "/home/arnavbansal/SEA/HMPD-Gen"
        img_dir = os.path.join(data_root, "images")

        # Create transforms
        train_transform = get_train_transforms(224)
        val_transform = get_val_transforms(224)

        # Create datasets for fold 0
        train_dataset, val_dataset = create_fold_datasets(
            fold=0,
            data_root=data_root,
            img_dir=img_dir,
            train_transform=train_transform,
            val_transform=val_transform
        )

        print(f"  Train dataset size: {len(train_dataset)}")
        print(f"  Val dataset size: {len(val_dataset)}")
        print(f"  Class distribution: {train_dataset.get_class_distribution()}")

        # Load a sample
        sample, label = train_dataset[0]
        print(f"  Sample shape: {sample.shape}")
        print(f"  Sample dtype: {sample.dtype}")
        print(f"  Sample min/max: {sample.min():.3f}/{sample.max():.3f}")
        print(f"  Label: {label}")

        print("  Data loading successful!")
        return True

    except Exception as e:
        print(f"  Data loading error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model():
    """Test model creation and forward pass."""
    print("\nTesting model...")
    try:
        from models.mchf_net import MCHFNet, create_model

        # Create model
        model = create_model(
            model_type='mchf_net',
            backbone='efficientnet_b3',
            num_classes=2,
            pretrained=False,  # Skip downloading for test
            dropout=0.3,
            use_confidence=True
        )

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Total parameters: {total_params:,}")

        # Test forward pass with dummy input
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = model.to(device)

        dummy_input = torch.randn(2, 3, 224, 224).to(device)
        with torch.no_grad():
            logits, confidence = model(dummy_input)

        print(f"  Input shape: {dummy_input.shape}")
        print(f"  Logits shape: {logits.shape}")
        print(f"  Confidence shape: {confidence.shape if confidence is not None else 'None'}")

        # Test get_features
        features = model.get_features(dummy_input)
        print(f"  Features shape: {features.shape}")

        # Test get_attention_maps
        ch_att, sp_att = model.get_attention_maps(dummy_input)
        print(f"  Channel attention shape: {ch_att.shape}")
        print(f"  Spatial attention shape: {sp_att.shape}")

        print("  Model test successful!")
        return True

    except Exception as e:
        print(f"  Model error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_losses():
    """Test loss functions."""
    print("\nTesting losses...")
    try:
        from models.losses import FocalLoss, CombinedLoss

        # Create loss
        criterion = CombinedLoss(
            cls_loss='focal',
            alpha=0.25,
            gamma=2.0,
            confidence_weight=0.1,
            num_classes=2
        )

        # Test with dummy data
        logits = torch.randn(4, 2)
        confidence = torch.sigmoid(torch.randn(4, 1))
        targets = torch.tensor([0, 1, 0, 1])

        loss_dict = criterion(logits, confidence, targets)
        print(f"  Total loss: {loss_dict['total'].item():.4f}")
        print(f"  Classification loss: {loss_dict['classification'].item():.4f}")
        print(f"  Confidence loss: {loss_dict['confidence'].item():.4f}")

        print("  Loss test successful!")
        return True

    except Exception as e:
        print(f"  Loss error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_evaluator():
    """Test evaluation metrics."""
    print("\nTesting evaluator...")
    try:
        from training.evaluator import Evaluator, format_results

        evaluator = Evaluator(num_classes=2)

        # Test with dummy predictions
        y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 0, 1, 1, 1, 1])
        y_proba = np.array([
            [0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.9, 0.1],
            [0.2, 0.8], [0.4, 0.6], [0.3, 0.7], [0.2, 0.8]
        ])

        results = evaluator.compute_metrics(y_true, y_pred, y_proba)
        print(format_results(results, prefix='  '))

        print("  Evaluator test successful!")
        return True

    except Exception as e:
        print(f"  Evaluator error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_config():
    """Test configuration loading."""
    print("\nTesting configuration...")
    try:
        from utils.config import Config

        # Test default config
        config = Config()
        print(f"  Default config: {config}")

        # Test YAML loading
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'configs', 'config.yaml'
        )
        if os.path.exists(config_path):
            config = Config.from_yaml(config_path)
            print(f"  Loaded config: {config}")

        print("  Config test successful!")
        return True

    except Exception as e:
        print(f"  Config error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("="*60)
    print("MCHF-Net Setup Test")
    print("="*60)

    results = {
        'imports': test_imports(),
        'config': test_config(),
        'data': test_data_loading(),
        'model': test_model(),
        'losses': test_losses(),
        'evaluator': test_evaluator(),
    }

    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    for test_name, passed in results.items():
        status = "PASSED" if passed else "FAILED"
        print(f"  {test_name:20s}: {status}")

    all_passed = all(results.values())
    print("\n" + "="*60)
    if all_passed:
        print("All tests passed! Ready to train.")
    else:
        print("Some tests failed. Please check the errors above.")
    print("="*60)

    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
