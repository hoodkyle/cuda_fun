"""Train a ViT solar head from NAIP chips."""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import Trainer, TrainingArguments

from loaders.naip_chip_inventory import inventory_naip_chips
from models.vit_factory import create_vit_bundle


@dataclass
class SolarChipRecord:
    path: Path
    label: int
    crop_mode: str
    seed: int


class SolarChipDataset(Dataset):
    def __init__(
        self,
        records: list[SolarChipRecord],
        image_processor,
        crop_size: int = 96,
    ) -> None:
        self.records = records
        self.image_processor = image_processor
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.records)

    def _choose_center_window(self, width: int, height: int) -> tuple[int, int]:
        if width <= self.crop_size or height <= self.crop_size:
            return 0, 0
        center_x = width // 2
        center_y = height // 2
        x0 = max(0, min(center_x - self.crop_size // 2, width - self.crop_size))
        y0 = max(0, min(center_y - self.crop_size // 2, height - self.crop_size))
        return x0, y0

    def _choose_random_window(self, width: int, height: int, seed: int) -> tuple[int, int]:
        if width <= self.crop_size or height <= self.crop_size:
            return 0, 0
        rng = random.Random(seed)
        max_x = width - self.crop_size
        max_y = height - self.crop_size
        return rng.randint(0, max_x), rng.randint(0, max_y)

    def _read_rgb_crop(self, path: Path, crop_mode: str, seed: int) -> np.ndarray:
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(path) as src:
            width = src.width
            height = src.height
            if crop_mode == "center":
                x0, y0 = self._choose_center_window(width, height)
            elif crop_mode == "random":
                x0, y0 = self._choose_random_window(width, height, seed)
            else:
                raise ValueError(f"Unknown crop mode: {crop_mode}")
            window = Window(x0, y0, self.crop_size, self.crop_size)
            data = src.read([1, 2, 3], window=window)

        data = np.transpose(data, (1, 2, 0))
        if data.dtype != np.uint8:
            data = np.clip(data, 0, 255).astype(np.uint8)
        return data

    def __getitem__(self, idx: int):
        record = self.records[idx]
        data = self._read_rgb_crop(record.path, record.crop_mode, record.seed)
        processed = self.image_processor(images=data, return_tensors="pt")
        pixel_values = processed["pixel_values"].squeeze(0)
        return {"pixel_values": pixel_values, "labels": record.label}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean().item()
    return {"accuracy": acc}


def compute_class_accuracy(model, dataset, device: torch.device, batch_size: int) -> dict[int, float]:
    model.eval()
    model.to(device)
    loader = DataLoader(dataset, batch_size=batch_size)
    counts = {0: 0, 1: 0}
    correct = {0: 0, 1: 0}

    with torch.no_grad():
        for batch in loader:
            inputs = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            output = model(pixel_values=inputs)
            logits = output["logits"] if isinstance(output, dict) else output.logits
            preds = logits.argmax(dim=-1)
            for label, pred in zip(labels, preds):
                label_item = int(label)
                counts[label_item] += 1
                if label_item == int(pred):
                    correct[label_item] += 1

    return {
        cls: (correct[cls] / counts[cls] * 100 if counts[cls] else 0.0)
        for cls in counts
    }


def train_solar_head(
    positive_dir: Path = Path("data/naip"),
    negative_dir: Path = Path("data/naip_negatives"),
    wri_csv: Path = Path("data/WRI/global_power_plant_database.csv"),
    num_positive: int = 350,
    num_negative: int = 350,
    negatives_per_tile: int = 1,
    crop_size: int = 224,
    model_name: str = "MVRL/satmaepp_ViT-L_pretrain_fmow_rgb",
    output_dir: Path = Path("runs/naip_solar_head"),
    batch_size: int = 8,
    epochs: int = 3,
    lr: float = 2e-5,
    eval_per_class: int = 100,
    seed: int = 42,
) -> None:
    print("Starting training with settings:")
    print(f"  model_name={model_name}")
    print(f"  crop_size={crop_size}")
    print(f"  num_positive={num_positive}")
    print(f"  num_negative={num_negative}")
    print(f"  negatives_per_tile={negatives_per_tile}")
    print(f"  eval_per_class={eval_per_class}")
    print(f"  batch_size={batch_size}")
    print(f"  epochs={epochs}")
    print(f"  lr={lr}")

    df, _ = inventory_naip_chips(positive_dir, negative_dir, wri_csv)

    pos_df = df[df["label"] == "positive"].copy()
    neg_df = df[df["label"] == "negative"].copy()

    if len(pos_df) < num_positive + eval_per_class:
        raise ValueError(
            f"Not enough positive chips: {len(pos_df)} < {num_positive + eval_per_class} "
            f"(training {num_positive} + eval {eval_per_class})"
        )
    if negatives_per_tile < 1:
        raise ValueError("negatives_per_tile must be >= 1")

    needed_negative_tiles = max(1, math.ceil(num_negative / negatives_per_tile))
    if len(neg_df) < needed_negative_tiles + eval_per_class:
        raise ValueError(
            f"Not enough negative tiles: {len(neg_df)} < {needed_negative_tiles + eval_per_class} "
            f"(training {needed_negative_tiles} + eval {eval_per_class})"
        )

    train_pos = pos_df.sample(n=num_positive, random_state=seed)
    remaining_pos = pos_df.drop(train_pos.index)
    eval_pos = remaining_pos.sample(n=eval_per_class, random_state=seed + 1)

    train_neg_tiles = neg_df.sample(n=needed_negative_tiles, random_state=seed)
    remaining_neg_tiles = neg_df.drop(train_neg_tiles.index)
    eval_neg_tiles = remaining_neg_tiles.sample(n=eval_per_class, random_state=seed + 1)

    print(
        "Sampling chips: "
        f"positives={len(train_pos)} centered crops, "
        f"negatives={needed_negative_tiles} tiles x {negatives_per_tile} random crops"
    )

    train_pos_records = [
        SolarChipRecord(path=Path(row["path"]), label=1, crop_mode="center", seed=seed)
        for _, row in train_pos.iterrows()
    ]

    train_neg_records: list[SolarChipRecord] = []
    neg_seed = seed + 1000
    for _, row in train_neg_tiles.iterrows():
        for sample_idx in range(negatives_per_tile):
            train_neg_records.append(
                SolarChipRecord(
                    path=Path(row["path"]),
                    label=0,
                    crop_mode="random",
                    seed=neg_seed + sample_idx,
                )
            )
        neg_seed += negatives_per_tile
    if len(train_neg_records) > num_negative:
        train_neg_records = train_neg_records[:num_negative]

    train_records = train_pos_records + train_neg_records
    print(f"Total training records: {len(train_records)}")

    eval_pos_records = [
        SolarChipRecord(path=Path(row["path"]), label=1, crop_mode="center", seed=seed + 2000)
        for _, row in eval_pos.iterrows()
    ]
    eval_neg_records: list[SolarChipRecord] = []
    eval_neg_seed = seed + 3000
    for _, row in eval_neg_tiles.iterrows():
        eval_neg_records.append(
            SolarChipRecord(
                path=Path(row["path"]),
                label=0,
                crop_mode="random",
                seed=eval_neg_seed,
            )
        )
        eval_neg_seed += 1
    eval_records = eval_pos_records + eval_neg_records

    bundle = create_vit_bundle(model_name, num_classes=2, labels=["non_solar", "solar"])
    bundle.image_processor.size = {"height": crop_size, "width": crop_size}

    train_ds = SolarChipDataset(train_records, bundle.image_processor, crop_size=crop_size)
    eval_ds = SolarChipDataset(eval_records, bundle.image_processor, crop_size=crop_size)

    print(f"Train records: {len(train_ds)}")
    print(f"Eval records: {len(eval_ds)}")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        num_train_epochs=epochs,
        logging_steps=25,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    trainer = Trainer(
        model=bundle.model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    print("Evaluating on held-out tiles...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_acc = compute_class_accuracy(trainer.model, eval_ds, device, batch_size=batch_size)
    for cls, acc in sorted(class_acc.items()):
        label = "solar" if cls == 1 else "non_solar"
        print(f"Accuracy for {label} tiles: {acc:.1f}%")

    trainer.save_model(str(output_dir))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--positive-dir", type=Path, default=Path("data/naip"))
    parser.add_argument("--negative-dir", type=Path, default=Path("data/naip_negatives"))
    parser.add_argument("--wri-csv", type=Path, default=Path("data/WRI/global_power_plant_database.csv"))
    parser.add_argument("--num-positive", type=int, default=350)
    parser.add_argument("--num-negative", type=int, default=350)
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--negatives-per-tile", type=int, default=1)
    parser.add_argument("--model-name", type=str, default="MVRL/satmae-vitbase-multispec-pretrain")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/naip_solar_head"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--eval-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_solar_head(
        positive_dir=args.positive_dir,
        negative_dir=args.negative_dir,
        wri_csv=args.wri_csv,
        num_positive=args.num_positive,
        num_negative=args.num_negative,
        crop_size=args.crop_size,
        negatives_per_tile=args.negatives_per_tile,
        model_name=args.model_name,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        eval_per_class=args.eval_per_class,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
