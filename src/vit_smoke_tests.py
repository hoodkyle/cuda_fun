import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification
import requests

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# 1) Load a pretrained ViT + its image preprocessor
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224")
model.to(device)
model.eval()

# 2) Grab a test image (just to prove the pipeline works)
url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png"
img = Image.open(requests.get(url, stream=True).raw).convert("RGB")

# 3) Preprocess -> run model
inputs = processor(images=img, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}

with torch.no_grad():
    out = model(**inputs)

print("logits shape:", tuple(out.logits.shape))
print("top class id:", int(out.logits.argmax(dim=-1).item()))
