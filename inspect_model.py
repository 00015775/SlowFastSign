import torch
import numpy as np

# Load the checkpoint
ckpt = torch.load('../weights/phoenix2014_dev_18.01_test_18.28.pt', map_location='cpu')

# See what keys are in the checkpoint
print("Top-level keys:", ckpt.keys())

# If it has model_state_dict
if 'model_state_dict' in ckpt:
    state_dict = ckpt['model_state_dict']
    print("\nNumber of layers:", len(state_dict))
    print("\nLayer names and shapes:")
    for k, v in state_dict.items():
        print(f"  {k}: {v.shape}")
    
    # If you want epoch info
    if 'epoch' in ckpt:
        print("\nSaved at epoch:", ckpt['epoch'])
else:
    # Maybe it's a raw state dict
    print("\nLayer names and shapes:")
    for k, v in ckpt.items():
        print(f"  {k}: {v.shape}")



