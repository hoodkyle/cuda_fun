"""ViT model factory for easy swapping of backbones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import json
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    AutoImageProcessor,
    AutoModel,
    AutoModelForImageClassification,
    ViTConfig,
)


class SimpleImageProcessor:
    def __init__(
        self,
        image_size: int,
        mean: list[float] | None = None,
        std: list[float] | None = None,
    ) -> None:
        self.size = {"height": image_size, "width": image_size}
        self.crop_size = self.size
        self.do_resize = True
        self.mean = mean or [0.485, 0.456, 0.406]
        self.std = std or [0.229, 0.224, 0.225]

    def __call__(self, images, return_tensors: str = "pt"):
        import numpy as np
        import torch
        from PIL import Image

        if isinstance(images, Image.Image):
            image = images
        else:
            image = Image.fromarray(images)

        image = image.resize((self.size["width"], self.size["height"]))
        data = np.asarray(image).astype("float32") / 255.0
        if data.ndim == 2:
            data = np.stack([data] * 3, axis=-1)
        data = (data - np.array(self.mean)) / np.array(self.std)
        tensor = torch.from_numpy(data).permute(2, 0, 1).unsqueeze(0)

        if return_tensors != "pt":
            raise ValueError("SimpleImageProcessor only supports return_tensors='pt'")
        return {"pixel_values": tensor}


@dataclass
class ViTBundle:
    model: nn.Module
    image_processor: AutoImageProcessor
    id2label: dict[int, str]
    label2id: dict[str, int]


def _wrap_base_model(base: nn.Module, num_classes: int) -> nn.Module:
    hidden_size = getattr(base.config, "hidden_size", None)
    if hidden_size is None:
        raise ValueError("Base model does not expose hidden_size; cannot attach classifier.")

    class WrappedModel(nn.Module):
        def __init__(self, backbone: nn.Module, dim: int, classes: int) -> None:
            super().__init__()
            self.backbone = backbone
            self.classifier = nn.Linear(dim, classes)

        def forward(self, pixel_values: torch.Tensor, labels: Optional[torch.Tensor] = None):
            outputs = self.backbone(pixel_values=pixel_values)
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                pooled = outputs.pooler_output
            else:
                pooled = outputs.last_hidden_state[:, 0]
            logits = self.classifier(pooled)
            loss = None
            if labels is not None:
                loss = nn.CrossEntropyLoss()(logits, labels)
            return {"loss": loss, "logits": logits}

    return WrappedModel(base, hidden_size, num_classes)


def create_vit_bundle(
    model_name: str,
    num_classes: int,
    labels: Optional[list[str]] = None,
    trust_remote_code: bool = True,
) -> ViTBundle:
    """Create a ViT model + processor bundle.

    Args:
        model_name: Hugging Face model name (e.g., "microsoft/satmae-base").
        num_classes: Number of output classes.
        labels: Optional list of label names.
    """

    if labels is None:
        labels = [str(i) for i in range(num_classes)]
    id2label = {i: name for i, name in enumerate(labels)}
    label2id = {name: i for i, name in enumerate(labels)}

    try:
        config = AutoConfig.from_pretrained(
            model_name,
            num_labels=num_classes,
            id2label=id2label,
            label2id=label2id,
            trust_remote_code=trust_remote_code,
        )
    except ValueError as exc:
        config_path = hf_hub_download(repo_id=model_name, filename="config.json", repo_type="model")
        with open(config_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        data.setdefault("model_type", "vit")
        data.update(
            {
                "id2label": id2label,
                "label2id": label2id,
                "num_labels": num_classes,
            }
        )
        config = ViTConfig(**data)

    img_size = getattr(config, "img_size", None)
    if img_size is None:
        img_size = getattr(config, "image_size", None)
    if img_size is None and getattr(config, "vision_config", None) is not None:
        img_size = getattr(config.vision_config, "image_size", None)
    if img_size is not None:
        config.image_size = img_size
        if getattr(config, "vision_config", None) is not None:
            config.vision_config.image_size = img_size

    image_processor = None
    processor_exc: Exception | None = None
    for loader in (AutoImageProcessor, AutoFeatureExtractor):
        try:
            image_processor = loader.from_pretrained(model_name, trust_remote_code=trust_remote_code)
            break
        except Exception as exc:
            processor_exc = exc
    if image_processor is None:
        fallback_size = getattr(config, "img_size", None)
        if fallback_size is None:
            fallback_size = getattr(config, "image_size", None)
        if fallback_size is None and getattr(config, "vision_config", None) is not None:
            fallback_size = getattr(config.vision_config, "image_size", None)
        fallback_size = fallback_size or 224
        mean = getattr(config, "image_mean", None)
        std = getattr(config, "image_std", None)
        image_processor = SimpleImageProcessor(image_size=fallback_size, mean=mean, std=std)

    try:
        model = AutoModelForImageClassification.from_pretrained(
            model_name, config=config, trust_remote_code=trust_remote_code
        )
    except Exception:
        base = AutoModel.from_pretrained(model_name, config=config, trust_remote_code=trust_remote_code)
        model = _wrap_base_model(base, num_classes)

    return ViTBundle(model=model, image_processor=image_processor, id2label=id2label, label2id=label2id)
