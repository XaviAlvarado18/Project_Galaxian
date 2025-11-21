# device.py
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Usando dispositivo:", DEVICE)
