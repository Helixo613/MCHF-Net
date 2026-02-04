"""
Configuration Management for MCHF-Net

Supports YAML configuration files with defaults and command-line overrides.
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class DataConfig:
    """Data configuration."""
    root_dir: str = "/home/arnavbansal/SEA/HMPD-Gen"
    img_dir: str = "images"
    fold_dir: str = "staticFolding/GT"
    num_folds: int = 5
    img_size: int = 224
    num_workers: int = 4


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str = "MCHFNet"
    backbone: str = "efficientnet_b3"
    pretrained: bool = True
    num_classes: int = 2
    dropout: float = 0.3
    use_confidence: bool = True


@dataclass
class TrainingConfig:
    """Training configuration."""
    epochs: int = 100
    batch_size: int = 32
    lr: float = 0.0001
    weight_decay: float = 0.01
    optimizer: str = "adamw"
    scheduler: str = "cosine_warm_restarts"
    loss: str = "focal"
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    confidence_weight: float = 0.1
    early_stopping_patience: int = 15
    mixed_precision: bool = True
    gradient_clip: float = 1.0


@dataclass
class AugmentationConfig:
    """Augmentation configuration."""
    use_augmentation: bool = True
    light_augmentation: bool = False


@dataclass
class Config:
    """Main configuration class."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    # Paths
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"

    # Experiment
    experiment_name: str = "mchf_net_experiment"
    seed: int = 42

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Config':
        """
        Load configuration from YAML file.

        Args:
            yaml_path: Path to YAML configuration file

        Returns:
            Config instance
        """
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        config = cls()

        # Update data config
        if 'data' in config_dict:
            for key, value in config_dict['data'].items():
                if hasattr(config.data, key):
                    setattr(config.data, key, value)

        # Update model config
        if 'model' in config_dict:
            for key, value in config_dict['model'].items():
                if hasattr(config.model, key):
                    setattr(config.model, key, value)

        # Update training config
        if 'training' in config_dict:
            for key, value in config_dict['training'].items():
                if hasattr(config.training, key):
                    setattr(config.training, key, value)

        # Update augmentation config
        if 'augmentation' in config_dict:
            for key, value in config_dict['augmentation'].items():
                if hasattr(config.augmentation, key):
                    setattr(config.augmentation, key, value)

        # Update top-level config
        for key in ['checkpoint_dir', 'log_dir', 'experiment_name', 'seed']:
            if key in config_dict:
                setattr(config, key, config_dict[key])

        return config

    def to_yaml(self, yaml_path: str):
        """
        Save configuration to YAML file.

        Args:
            yaml_path: Path to save YAML file
        """
        config_dict = {
            'data': {
                'root_dir': self.data.root_dir,
                'img_dir': self.data.img_dir,
                'fold_dir': self.data.fold_dir,
                'num_folds': self.data.num_folds,
                'img_size': self.data.img_size,
                'num_workers': self.data.num_workers,
            },
            'model': {
                'name': self.model.name,
                'backbone': self.model.backbone,
                'pretrained': self.model.pretrained,
                'num_classes': self.model.num_classes,
                'dropout': self.model.dropout,
                'use_confidence': self.model.use_confidence,
            },
            'training': {
                'epochs': self.training.epochs,
                'batch_size': self.training.batch_size,
                'lr': self.training.lr,
                'weight_decay': self.training.weight_decay,
                'optimizer': self.training.optimizer,
                'scheduler': self.training.scheduler,
                'loss': self.training.loss,
                'focal_alpha': self.training.focal_alpha,
                'focal_gamma': self.training.focal_gamma,
                'confidence_weight': self.training.confidence_weight,
                'early_stopping_patience': self.training.early_stopping_patience,
                'mixed_precision': self.training.mixed_precision,
                'gradient_clip': self.training.gradient_clip,
            },
            'augmentation': {
                'use_augmentation': self.augmentation.use_augmentation,
                'light_augmentation': self.augmentation.light_augmentation,
            },
            'checkpoint_dir': self.checkpoint_dir,
            'log_dir': self.log_dir,
            'experiment_name': self.experiment_name,
            'seed': self.seed,
        }

        os.makedirs(os.path.dirname(yaml_path) or '.', exist_ok=True)
        with open(yaml_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    def get_img_dir(self) -> str:
        """Get full path to images directory."""
        return os.path.join(self.data.root_dir, self.data.img_dir)

    def get_fold_dir(self) -> str:
        """Get full path to fold directory."""
        return os.path.join(self.data.root_dir, self.data.fold_dir)

    def get_checkpoint_path(self, fold: int) -> str:
        """Get checkpoint directory for a specific fold."""
        return os.path.join(self.checkpoint_dir, self.experiment_name, f'fold_{fold}')

    def __str__(self) -> str:
        """String representation of config."""
        return (
            f"Config(\n"
            f"  Experiment: {self.experiment_name}\n"
            f"  Model: {self.model.name} ({self.model.backbone})\n"
            f"  Training: {self.training.epochs} epochs, lr={self.training.lr}\n"
            f"  Data: {self.data.root_dir}\n"
            f")"
        )
