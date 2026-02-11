import torch
from gaussian_renderer import GaussianModel, render
from scene import FlameGaussianModel
from argparse import ArgumentParser
from PIL import Image
import numpy as np

# Simple camera class
class SimpleCamera:
    def __init__(self, width=800, height=600):
        self.image_width = width
        self.image_height = height
        self.FoVx = 0.6
        self.FoVy = 0.4
        
        # Camera pose (looking at origin)
        self.camera_center = torch.tensor([0.0, 0.0, 2.0]).cuda()
        
        # View matrix
        view_matrix = torch.eye(4).cuda()
        view_matrix[:3, 3] = -self.camera_center
        self.world_view_transform = view_matrix.T
        
        # Projection
        self.full_proj_transform = view_matrix.T

# Parse args
parser = ArgumentParser()
parser.add_argument("--point_path", type=str, required=True)
parser.add_argument("--output", type=str, default="output.png")
args = parser.parse_args()

# Load model
print(f"Loading {args.point_path}...")
gaussians = FlameGaussianModel(sh_degree=3)
gaussians.load_ply(args.point_path, has_target=False)

# Setup camera
cam = SimpleCamera(800, 600)

# Render
print("Rendering...")
bg_color = torch.tensor([1.0, 1.0, 1.0]).cuda()

class PipelineParams:
    def __init__(self):
        self.compute_cov3D_python = False
        self.convert_SHs_python = False
        self.debug = False

pipeline = PipelineParams()

with torch.no_grad():  # <-- התיקון כאן!
    rendering = render(cam, gaussians, pipeline, bg_color)
    image = rendering["render"]

    # Save
    print(f"Saving to {args.output}...")
    img_np = (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(img_np).save(args.output)
    print("Done!")
