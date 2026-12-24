"""Unit and data-integrity tests for Phase 2 preprocessing."""

import json

from src.config import PROJECT_ROOT, load_config
from src.data import clean_text, load_processed_splits, normalize_for_dedup


def test_clean_text_preserves_context():
    assert clean_text("  Hello   world! \n\t ") == "Hello world!"
    assert clean_text("Where is my card?") == "Where is my card?"


def test_label_mapping_has_77_intents():
    cfg = load_config()
    mapping_path = PROJECT_ROOT / cfg.data.label_mapping_path
    assert mapping_path.exists()

    with mapping_path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)

    id2label = mapping["id2label"]
    label2id = mapping["label2id"]
    assert len(id2label) == 77
    assert len(label2id) == 77
    for idx_str, name in id2label.items():
        assert label2id[name] == int(idx_str)


def test_processed_splits_no_leakage_and_all_classes():
    cfg = load_config()
    train_df, val_df, test_df = load_processed_splits(PROJECT_ROOT / cfg.data.processed_dir)

    for df in (train_df, val_df, test_df):
        assert len(df) > 0
        assert df["text"].isna().sum() == 0
        assert (df["text"].str.strip() == "").sum() == 0
        assert df["label"].nunique() == 77

    train_norm = set(train_df["text"].map(normalize_for_dedup))
    val_norm = set(val_df["text"].map(normalize_for_dedup))
    test_norm = set(test_df["text"].map(normalize_for_dedup))

    assert len(train_norm.intersection(val_norm)) == 0
    assert len(train_norm.intersection(test_norm)) == 0
    assert len(val_norm.intersection(test_norm)) == 0
