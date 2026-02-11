import sys
import torch

print("Python executable:")
print(sys.executable)
print()

print("Python version:")
print(sys.version)
print()

print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
