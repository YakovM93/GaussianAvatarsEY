import sys
import os

print("Testing imports...")
try:
    print("Importing torch...")
    import torch
    print(f"Torch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"Failed to import torch: {e}")

try:
    print("Importing nvdiffrast...")
    import nvdiffrast.torch as dr
    print("nvdiffrast imported successfully")
except Exception as e:
    print(f"Failed to import nvdiffrast: {e}")

try:
    print("Importing gaussian_renderer...")
    sys.path.append(os.getcwd())
    from gaussian_renderer import GaussianModel
    print("gaussian_renderer imported successfully")
except Exception as e:
    print(f"Failed to import gaussian_renderer: {e}")
