import torch
import os
import sys
import math
import numpy as np
from PIL import Image
from argparse import ArgumentParser

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gaussian_renderer import GaussianModel, FlameGaussianModel, render
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix

def setup_camera(center, dist, elevation, azimuth, up_vec):
    # Calculate eye position
    # elevation: angle from XZ plane (radians)
    # azimuth: angle in XZ plane (radians)
    
    y = math.sin(elevation) * dist
    r_xz = math.cos(elevation) * dist
    x = math.sin(azimuth) * r_xz
    z = math.cos(azimuth) * r_xz
    
    eye = center + np.array([x, y, z])
    look_at = center
    
    # LookAt matrix
    zaxis = (eye - look_at)
    zaxis = zaxis / np.linalg.norm(zaxis)
    xaxis = np.cross(up_vec, zaxis)
    xaxis = xaxis / np.linalg.norm(xaxis)
    yaxis = np.cross(zaxis, xaxis)
    
    view_matrix = np.eye(4)
    view_matrix[:3, 0] = xaxis
    view_matrix[:3, 1] = yaxis
    view_matrix[:3, 2] = zaxis
    view_matrix[:3, 3] = eye
    
    # Invert for World2View
    w2v = np.linalg.inv(view_matrix)
    
    world_view_transform = torch.tensor(w2v).float().cuda().transpose(0, 1)
    
    width = 800
    height = 800
    fov_y = math.radians(45)
    fov_x = 2 * math.atan(math.tan(fov_y / 2) * (width / height))
    
    projection_matrix = getProjectionMatrix(znear=0.1, zfar=dist*10, fovX=fov_x, fovY=fov_y).transpose(0,1).cuda()
    full_proj_transform = (world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
    
    return MiniCam(width, height, fov_y, fov_x, 0.1, dist*10, world_view_transform, full_proj_transform, timestep=0)

def test_orientations():
    print("Loading model...")
    point_path = "output/074/point_cloud/iteration_600000/point_cloud.ply"
    gaussians = FlameGaussianModel(3)
    gaussians.load_ply(point_path, has_target=False, motion_path=None, disable_fid=[])
    
    xyz = gaussians._xyz.detach().cpu().numpy()
    center = xyz.mean(axis=0)
    radius = np.linalg.norm(xyz - center, axis=1).max()
    dist = radius * 2.0
    
    print(f"Center: {center}, Radius: {radius}")
    
    class SimplePipelineConfig:
        def __init__(self):
            self.debug = False
            self.compute_cov3D_python = False
            self.convert_SHs_python = False
    pipeline_config = SimplePipelineConfig()
    bg_color = torch.tensor([0.0, 0.0, 0.0]).cuda() # Black background
    
    configs = [
        ("front_up_y", 0, 0, [0, 1, 0]),
        ("front_up_neg_y", 0, 0, [0, -1, 0]),
        ("side_up_y", 0, math.pi/2, [0, 1, 0]),
        ("top_up_z", math.pi/2, 0, [0, 0, 1]),
    ]
    
    for name, elev, azim, up in configs:
        print(f"Rendering {name}...")
        cam = setup_camera(center, dist, elev, azim, np.array(up))
        
        render_pkg = render(cam, gaussians, pipeline_config, bg_color, scaling_modifier=1.0)
        image = render_pkg["render"].permute(1, 2, 0)
        image = torch.clamp(image, 0, 1)
        image = (image.detach().cpu().numpy() * 255).astype(np.uint8)
        
        Image.fromarray(image).save(f"render_{name}.jpg")
        print(f"Saved render_{name}.jpg")

if __name__ == "__main__":
    test_orientations()
