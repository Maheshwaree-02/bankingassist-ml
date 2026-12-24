"""Configuration loader and deterministic seeding utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ProjectSettings(BaseModel):
    name: str
    seed: int = 42


class DataSettings(BaseModel):
    dataset_name: str = "PolyAI/banking77"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    label_mapping_path: str = "configs/label_mapping.json"
    val_size: float = 0.15


class MLflowSettings(BaseModel):
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "BankingAssist-Intent-Classification"


class BaselineSettings(BaseModel):
    model_dir: str = "models/baseline"
    model_filename: str = "tfidf_lr.joblib"
    max_features: int = 30000
    ngram_range: tuple[int, int] = (1, 2)
    c_value: float = 5.0
    max_iter: int = 1000


class DistilBertSettings(BaseModel):
    pretrained_model_name: str = "distilbert-base-uncased"
    model_dir: str = "models/distilbert"
    num_labels: int = 77
    max_length: int = 128
    batch_size: int = 16
    epochs: int = 5
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 2


class RoutingSettings(BaseModel):
    config_path: str = "configs/intent_routing.yaml"
    high_confidence_threshold: float = 0.80
    low_confidence_threshold: float = 0.55
    min_margin: float = 0.15
    min_query_chars: int = 3


class AppConfig(BaseModel):
    project: ProjectSettings
    data: DataSettings
    mlflow: MLflowSettings
    baseline: BaselineSettings
    distilbert: DistilBertSettings
    routing: RoutingSettings


def load_config(config_path: str | Path = PROJECT_ROOT / "configs" / "config.yaml") -> AppConfig:
    """Load YAML configuration into a validated AppConfig model."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    return AppConfig(**raw)


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    """Select the best available compute device: CUDA -> MPS -> CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
