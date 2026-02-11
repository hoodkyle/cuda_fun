"""Inspect a Hugging Face ViT to report expected image sizes."""

from __future__ import annotations

import argparse
import json
import os
import sys

from huggingface_hub import login
from transformers import AutoConfig, AutoFeatureExtractor, AutoImageProcessor


def main() -> int:
    parser = argparse.ArgumentParser(description="Dump ViT model image requirements")
    parser.add_argument(
        "model",
        type=str,
        nargs="?",
        default="MVRL/satmae-vitbase-multispec-pretrain",
        help="Hugging Face model identifier",
    )
    parser.add_argument("--token", type=str, help="Hugging Face access token")
    parser.add_argument("--repo-type", type=str, default="model", help="Repository type (model/dataset)")
    args = parser.parse_args()

    if args.token:
        login(token=args.token, add_to_git_credential=False)

    use_auth_token = args.token or os.environ.get("HF_TOKEN")

    processor = None
    processor_exc: Exception | None = None
    for loader in (AutoImageProcessor, AutoFeatureExtractor):
        config = None
        try:
            config = AutoConfig.from_pretrained(
                args.model,
                use_auth_token=use_auth_token,
            )
        except Exception as exc:  # pragma: no cover - script only
            print("Failed to load config:", exc, file=sys.stderr)
            return 1

        processor = None
        processor_exc: Exception | None = None
        for loader in (AutoImageProcessor, AutoFeatureExtractor):
            try:
                processor = loader.from_pretrained(args.model, use_auth_token=use_auth_token)
                break
            except Exception as exc:  # pragma: no cover - script only
                processor_exc = exc

    print("Model:", args.model)
    if processor:
        print("Processor type:", type(processor).__name__)
        print("Image processor size:", getattr(processor, "size", None))
        print("Image processor crop size:", getattr(processor, "crop_size", None))
        print("Image processor do_resize:", getattr(processor, "do_resize", None))
    else:
        print("Processor unavailable:", processor_exc)
    print("AutoConfig:")
    print(json.dumps({
        "image_size": getattr(config, "image_size", None),
        "vision_config": {
            "image_size": getattr(getattr(config, "vision_config", None), "image_size", None),
            "num_channels": getattr(getattr(config, "vision_config", None), "num_channels", None),
            "patch_size": getattr(getattr(config, "vision_config", None), "patch_size", None),
        },
        "num_channels": getattr(config, "num_channels", None),
        "patch_size": getattr(config, "patch_size", None),
    }, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
