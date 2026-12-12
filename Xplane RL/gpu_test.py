import torch

print("PyTorch version:", torch.__version__)

print("MPS built:", torch.backends.mps.is_built())

print("MPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    print("GPU:", torch.device("mps"))