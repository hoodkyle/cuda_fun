"""Integration smoke test for the NAIP ViT solar head pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from models.train_solar_head import train_solar_head


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test for the NAIP solar head pipeline")
    parser.add_argument("--positive-dir", type=Path, default=Path("data/naip"))
    parser.add_argument("--negative-dir", type=Path, default=Path("data/naip_negatives"))
    parser.add_argument("--wri-csv", type=Path, default=Path("data/WRI/global_power_plant_database.csv"))
    parser.add_argument("--model-name", type=str, default="MVRL/satmaepp_ViT-L_pretrain_fmow_rgb")
    parser.add_argument("--num-positive", type=int, default=800)
    parser.add_argument("--num-negative", type=int, default=350)
    parser.add_argument("--negatives-per-tile", type=int, default=1)
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/test_solar_head"))
    parser.add_argument("--eval-per-class", type=int, default=100)
    args = parser.parse_args()

    print("Starting short training run...")
    train_solar_head(
        positive_dir=args.positive_dir,
        negative_dir=args.negative_dir,
        wri_csv=args.wri_csv,
        num_positive=args.num_positive,
        num_negative=args.num_negative,
        negatives_per_tile=args.negatives_per_tile,
        crop_size=args.crop_size,
        model_name=args.model_name,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        eval_per_class=args.eval_per_class,
        seed=args.seed,
    )

    print("Done.")


if __name__ == "__main__":
    main()
