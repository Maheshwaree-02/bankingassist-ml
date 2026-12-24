"""Fine-tune DistilBERT for 77-class banking intent classification with PyTorch & MLflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.config import PROJECT_ROOT, AppConfig, get_device, load_config, set_seed
from src.data import load_processed_splits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class IntentDataset(Dataset):
    """PyTorch Dataset wrapping pre-tokenized banking queries and integer labels."""

    def __init__(self, encodings: dict[str, list[list[int]]], labels: list[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def evaluate_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Evaluate model on a DataLoader and return metrics, logits, and true labels."""
    model.eval()
    total_loss = 0.0
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    with torch.inference_mode():
        for batch in dataloader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            outputs = model(**inputs, labels=labels)
            total_loss += outputs.loss.item() * labels.size(0)
            all_logits.append(outputs.logits.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    preds_np = np.argmax(logits_np, axis=1)

    metrics = {
        "loss": float(total_loss / len(labels_np)),
        "accuracy": float(accuracy_score(labels_np, preds_np)),
        "macro_precision": float(precision_score(labels_np, preds_np, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels_np, preds_np, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(labels_np, preds_np, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels_np, preds_np, average="weighted", zero_division=0)),
    }
    return metrics, logits_np, labels_np


def save_training_curves(history: list[dict[str, float]], out_path: Path) -> None:
    """Plot and save training/validation loss and validation Macro F1 curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(h["epoch"]) for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    axes[0].set_title("DistilBERT Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], marker="o", color="#2f855a", label="Val Macro F1")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], marker="^", color="#2b6cb0", label="Val Accuracy")
    axes[1].set_title("Validation Macro F1 & Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def train_distilbert(cfg: AppConfig) -> dict[str, float]:
    """Fine-tune DistilBERT with AdamW, linear warmup, gradient clipping, and early stopping."""
    set_seed(cfg.project.seed)
    device = get_device()
    print(f"Training DistilBERT on device: {device}")

    train_df, val_df, _ = load_processed_splits(PROJECT_ROOT / cfg.data.processed_dir)
    with (PROJECT_ROOT / cfg.data.label_mapping_path).open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    id2label = {int(k): v for k, v in mapping["id2label"].items()}
    label2id = {k: int(v) for k, v in mapping["label2id"].items()}

    tokenizer = AutoTokenizer.from_pretrained(cfg.distilbert.pretrained_model_name)
    train_enc = tokenizer(
        train_df["text"].tolist(),
        truncation=True,
        max_length=cfg.distilbert.max_length,
    )
    val_enc = tokenizer(
        val_df["text"].tolist(),
        truncation=True,
        max_length=cfg.distilbert.max_length,
    )

    train_dataset = IntentDataset(train_enc, train_df["label"].astype(int).tolist())
    val_dataset = IntentDataset(val_enc, val_df["label"].astype(int).tolist())

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.distilbert.batch_size,
        shuffle=True,
        collate_fn=collator,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.distilbert.batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        pin_memory=pin_memory,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.distilbert.pretrained_model_name,
        num_labels=cfg.distilbert.num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.distilbert.learning_rate,
        weight_decay=cfg.distilbert.weight_decay,
    )
    total_steps = len(train_loader) * cfg.distilbert.epochs
    warmup_steps = int(total_steps * cfg.distilbert.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    model_dir = PROJECT_ROOT / cfg.distilbert.model_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    curves_path = PROJECT_ROOT / "reports" / "figures" / "distilbert_training_curves.png"

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    best_val_f1 = -1.0
    best_metrics: dict[str, float] = {}
    patience_counter = 0
    history: list[dict[str, float]] = []

    with mlflow.start_run(run_name="distilbert_base_uncased"):
        mlflow.log_params(
            {
                "model_family": "distilbert",
                "pretrained_model": cfg.distilbert.pretrained_model_name,
                "max_length": cfg.distilbert.max_length,
                "batch_size": cfg.distilbert.batch_size,
                "epochs": cfg.distilbert.epochs,
                "learning_rate": cfg.distilbert.learning_rate,
                "weight_decay": cfg.distilbert.weight_decay,
                "warmup_ratio": cfg.distilbert.warmup_ratio,
                "max_grad_norm": cfg.distilbert.max_grad_norm,
                "device": str(device),
                "seed": cfg.project.seed,
            }
        )

        for epoch in range(1, cfg.distilbert.epochs + 1):
            model.train()
            running_loss = 0.0
            total_samples = 0

            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                labels = batch["labels"].to(device)
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

                outputs = model(**inputs, labels=labels)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.distilbert.max_grad_norm)
                optimizer.step()
                scheduler.step()

                bs = labels.size(0)
                running_loss += loss.item() * bs
                total_samples += bs

            train_loss = running_loss / total_samples
            val_metrics, val_logits, val_labels = evaluate_epoch(model, val_loader, device)

            epoch_record = {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_weighted_f1": val_metrics["weighted_f1"],
            }
            history.append(epoch_record)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_weighted_f1": val_metrics["weighted_f1"],
                },
                step=epoch,
            )

            print(
                f"Epoch {epoch}/{cfg.distilbert.epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
                f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_acc={val_metrics['accuracy']:.4f}"
            )

            if val_metrics["macro_f1"] > best_val_f1:
                best_val_f1 = val_metrics["macro_f1"]
                best_metrics = val_metrics
                patience_counter = 0

                model.save_pretrained(model_dir)
                tokenizer.save_pretrained(model_dir)
                np.save(model_dir / "val_logits.npy", val_logits)
                np.save(model_dir / "val_labels.npy", val_labels)
                print(f"  -> Saved new best checkpoint (val_macro_f1={best_val_f1:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= cfg.distilbert.early_stopping_patience:
                    print(f"Early stopping triggered at epoch {epoch}.")
                    break

        with (model_dir / "training_history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        save_training_curves(history, curves_path)
        mlflow.log_metrics({f"best_val_{k}": v for k, v in best_metrics.items()})
        mlflow.log_artifact(str(curves_path))
        mlflow.log_artifact(str(model_dir / "training_history.json"))

    print(f"\nBest DistilBERT val_macro_f1={best_val_f1:.4f} saved to {model_dir}")
    return best_metrics


if __name__ == "__main__":
    config = load_config()
    train_distilbert(config)
