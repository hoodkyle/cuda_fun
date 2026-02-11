import torch
import inspect
import traceback
import json
from pathlib import Path
from PIL import Image
from datasets import load_dataset, DatasetDict
from datasets.exceptions import DatasetNotFoundError
import torchvision
from transformers import (
    ViTImageProcessor,
    ViTForImageClassification,
    TrainingArguments,
    Trainer,
)
import evaluate
import numpy as np

MODEL_NAME = "google/vit-base-patch16-224"
DATASET_NAME = "eurosat"

def main():
    def log_debug(payload):
        try:
            with Path("error.log").open("a", encoding="utf-8") as f:
                f.write("\n[DEBUG]\n")
                f.write(json.dumps(payload, indent=2, default=str))
                f.write("\n")
        except Exception:
            pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # 1) Load dataset
    data_root = Path("data/eurosat")
    candidate_dirs = [
        data_root / "eurosat" / "2750",
        data_root / "EuroSAT",
        data_root / "eurosat",
        data_root,
    ]
    imagefolder_dir = None
    for cand in candidate_dirs:
        if cand.exists() and any(p.is_dir() for p in cand.iterdir()):
            imagefolder_dir = cand
            break

    if imagefolder_dir is not None:
        ds = load_dataset("imagefolder", data_dir=str(imagefolder_dir))
    else:
        try:
            ds = load_dataset(DATASET_NAME)
        except DatasetNotFoundError:
            print(f"Dataset '{DATASET_NAME}' not found on Hub. Falling back to torchvision EuroSAT...")
            torchvision.datasets.EuroSAT(root=data_root, download=True)
            # Try again after download
            imagefolder_dir = None
            for cand in candidate_dirs:
                if cand.exists() and any(p.is_dir() for p in cand.iterdir()):
                    imagefolder_dir = cand
                    break
            if imagefolder_dir is None:
                raise RuntimeError("Could not locate EuroSAT image folder after download.")
            ds = load_dataset("imagefolder", data_dir=str(imagefolder_dir))
    print(ds)
    print(ds.keys())
    log_debug({
        "dataset_keys": list(ds.keys()),
        "train_columns": list(ds["train"].column_names) if "train" in ds else None,
        "validation_columns": list(ds["validation"].column_names) if "validation" in ds else None,
        "test_columns": list(ds["test"].column_names) if "test" in ds else None,
    })

    # Robust split handling
    if "train" in ds and "validation" in ds and "test" in ds:
        train_ds = ds["train"]
        val_ds = ds["validation"]
        test_ds = ds["test"]
    elif "train" in ds and "test" in ds:
        split = ds["train"].train_test_split(test_size=0.15, seed=42)
        train_ds = split["train"]
        val_ds = split["test"]
        test_ds = ds["test"]
    elif "train" in ds and "validation" in ds:
        split = ds["train"].train_test_split(test_size=0.15, seed=42)
        train_ds = split["train"]
        val_ds = split["test"]
        test_ds = ds["validation"]
    elif "train" in ds:
        split = ds["train"].train_test_split(test_size=0.2, seed=42)
        val_test = split["test"].train_test_split(test_size=0.5, seed=42)
        train_ds = split["train"]
        val_ds = val_test["train"]
        test_ds = val_test["test"]
    else:
        raise RuntimeError("No train split found in dataset.")

    # Robust label column handling
    if "label" in train_ds.column_names:
        label_col = "label"
    elif "labels" in train_ds.column_names:
        label_col = "labels"
    else:
        raise RuntimeError(f"No label column found. Columns: {train_ds.column_names}")

    # Robust image column handling
    possible_image_cols = ["image", "img", "pixel_values", "path", "file", "filepath"]
    image_col = next((c for c in possible_image_cols if c in train_ds.column_names), None)
    if image_col is None:
        raise RuntimeError(f"No image column found. Columns: {train_ds.column_names}")

    label_feature = train_ds.features[label_col]
    if hasattr(label_feature, "names") and label_feature.names is not None:
        labels = label_feature.names
    else:
        labels = sorted(set(train_ds[label_col]))
    id2label = {i: name for i, name in enumerate(labels)}
    label2id = {name: i for i, name in enumerate(labels)}

    # 2) Preprocessor
    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)

    def transform(batch):
        # Support various image/label column formats
        try:
            # If the batch is already processed, pass through.
            if "pixel_values" in batch and "labels" in batch:
                return batch

            active_image_col = image_col if image_col in batch else None
            if active_image_col is None:
                for c in possible_image_cols:
                    if c in batch:
                        active_image_col = c
                        break

            active_label_col = label_col if label_col in batch else None
            if active_label_col is None:
                for c in ("label", "labels"):
                    if c in batch:
                        active_label_col = c
                        break

            if active_image_col is None or active_label_col is None:
                raise KeyError("Missing expected image/label keys")

            if active_image_col in {"path", "file", "filepath"}:
                images = [Image.open(p).convert("RGB") for p in batch[active_image_col]]
            else:
                images = batch[active_image_col]
            inputs = processor(images=images, return_tensors="pt")
            inputs["labels"] = torch.tensor(batch[active_label_col])
            return inputs
        except KeyError:
            log_debug({
                "transform_keyerror": True,
                "batch_keys": list(batch.keys()),
                "image_col": image_col,
                "label_col": label_col,
            })
            raise

    # Use set_transform so we don't duplicate the full processed dataset on disk
    train_ds = train_ds.with_transform(transform)
    val_ds = val_ds.with_transform(transform)
    test_ds = test_ds.with_transform(transform)

    # 3) Model
    model = ViTForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(device)

    # 4) Metrics
    accuracy = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels_np = eval_pred
        preds = np.argmax(logits, axis=-1)
        return accuracy.compute(predictions=preds, references=labels_np)

    # 5) Training args (small + safe defaults)
    args_kwargs = {
        "output_dir": "runs/eurosat_vit",
        "logging_dir": "runs/eurosat_vit/logs",
        "per_device_train_batch_size": 32,
        "per_device_eval_batch_size": 64,
        "num_train_epochs": 2,
        "learning_rate": 5e-5,
        "warmup_ratio": 0.1,
        "weight_decay": 0.01,
        "evaluation_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "accuracy",
        "fp16": True,                  # good default on NVIDIA
        "report_to": "none",           # no wandb for now
        "remove_unused_columns": False,
    }

    params = inspect.signature(TrainingArguments).parameters
    if "evaluation_strategy" not in params and "eval_strategy" in params:
        args_kwargs["eval_strategy"] = args_kwargs.pop("evaluation_strategy")

    args = TrainingArguments(
        **{k: v for k, v in args_kwargs.items() if k in params}
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=processor,  # yes, still called tokenizer in Trainer API
        compute_metrics=compute_metrics,
    )

    trainer.train()

    print("\nEvaluating on test set...")
    metrics = trainer.evaluate(test_ds)
    print(metrics)

if __name__ == "__main__":
    try:
        main()
    except Exception:
        err_path = Path("error.log")
        with err_path.open("a", encoding="utf-8") as f:
            f.write("\n[TRACEBACK]\n")
            f.write(traceback.format_exc())
        raise
