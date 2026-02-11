"""Fine-tune a ViT on NAIP chips.

Example labels CSV format:
filename,label
naip_WRI0001.tif,1
naip_NEG0001.tif,0
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import Trainer, TrainingArguments

from datasets.naip_chip_dataset import NaipChipDataset, load_naip_labels_csv
from models.vit_factory import create_vit_bundle


def split_records(records, val_ratio: float, seed: int):
    rng = random.Random(seed)
    idxs = list(range(len(records)))
    rng.shuffle(idxs)
    split = int(len(idxs) * (1 - val_ratio))
    train_idx = idxs[:split]
    val_idx = idxs[split:]
    train = [records[i] for i in train_idx]
    val = [records[i] for i in val_idx]
    return train, val


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean().item()
    return {"accuracy": acc}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--naip-dir", type=Path, default=Path("data/naip"))
    parser.add_argument("--model-name", type=str, default="microsoft/satmae-base")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/naip_vit"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = load_naip_labels_csv(args.labels_csv, args.naip_dir)
    labels = sorted({r.label for r in records})
    label_names = [str(l) for l in labels]

    bundle = create_vit_bundle(args.model_name, num_classes=len(labels), labels=label_names)

    train_records, val_records = split_records(records, args.val_ratio, args.seed)
    train_ds = NaipChipDataset(train_records, bundle.image_processor, image_size=args.image_size)
    val_ds = NaipChipDataset(val_records, bundle.image_processor, image_size=args.image_size)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = Trainer(
        model=bundle.model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(str(args.output_dir))


if __name__ == "__main__":
    main()
