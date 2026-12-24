"""Data cleaning, leakage removal, stratified splitting, and label mapping."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pandas as pd
from datasets import load_from_disk
from sklearn.model_selection import train_test_split

from src.config import PROJECT_ROOT, AppConfig, load_config, set_seed


def clean_text(text: str) -> str:
    """Normalize Unicode (NFC) and collapse repeated whitespace without stripping context."""
    normalized = unicodedata.normalize("NFC", text)
    return " ".join(normalized.split())


def normalize_for_dedup(text: str) -> str:
    """Canonical lowercase key for detecting duplicate/overlapping queries."""
    return clean_text(text).lower()


def prepare_splits(cfg: AppConfig) -> dict[str, int]:
    """Clean raw Banking77 data, remove cross-split leakage, and save train/val/test splits."""
    set_seed(cfg.project.seed)

    raw_dir = PROJECT_ROOT / cfg.data.raw_dir
    processed_dir = PROJECT_ROOT / cfg.data.processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)

    label_mapping_path = PROJECT_ROOT / cfg.data.label_mapping_path
    label_mapping_path.parent.mkdir(parents=True, exist_ok=True)

    ds = load_from_disk(str(raw_dir))
    label_names: list[str] = ds["train"].features["label"].names

    id2label = {str(idx): name for idx, name in enumerate(label_names)}
    label2id = {name: idx for idx, name in enumerate(label_names)}

    with label_mapping_path.open("w", encoding="utf-8") as f:
        json.dump({"id2label": id2label, "label2id": label2id}, f, indent=2)

    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()

    for df in (train_df, test_df):
        df["text"] = df["text"].astype(str).map(clean_text)
        df["intent"] = df["label"].map(lambda idx: label_names[int(idx)])
        df["_norm"] = df["text"].map(normalize_for_dedup)

    # Drop empty rows if any exist
    train_df = train_df[train_df["text"].str.len() > 0].copy()
    test_df = test_df[test_df["text"].str.len() > 0].copy()

    # Deduplicate within train while keeping the official test split untouched
    train_before = len(train_df)
    train_df = train_df.drop_duplicates(subset=["_norm"], keep="first").copy()
    dedup_removed = train_before - len(train_df)

    # Remove cross-split leakage from train (never modify official test set)
    test_norm_set = set(test_df["_norm"])
    leakage_mask = train_df["_norm"].isin(test_norm_set)
    leakage_removed = int(leakage_mask.sum())
    train_df = train_df[~leakage_mask].copy()

    # Stratified split of cleaned train into train + validation
    train_split, val_split = train_test_split(
        train_df.drop(columns=["_norm"]),
        test_size=cfg.data.val_size,
        stratify=train_df["label"],
        random_state=cfg.project.seed,
    )
    test_split = test_df.drop(columns=["_norm"])

    train_split.reset_index(drop=True).to_parquet(processed_dir / "train.parquet", index=False)
    val_split.reset_index(drop=True).to_parquet(processed_dir / "val.parquet", index=False)
    test_split.reset_index(drop=True).to_parquet(processed_dir / "test.parquet", index=False)

    return {
        "train_raw": train_before,
        "dedup_removed": dedup_removed,
        "leakage_removed": leakage_removed,
        "train_final": len(train_split),
        "val_final": len(val_split),
        "test_final": len(test_split),
    }


def load_processed_splits(
    processed_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load processed train, validation, and test DataFrames."""
    base = Path(processed_dir) if processed_dir else PROJECT_ROOT / "data" / "processed"
    return (
        pd.read_parquet(base / "train.parquet"),
        pd.read_parquet(base / "val.parquet"),
        pd.read_parquet(base / "test.parquet"),
    )


if __name__ == "__main__":
    config = load_config()
    summary = prepare_splits(config)
    print("Preprocessing complete:", summary)
