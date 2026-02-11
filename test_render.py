import torch
import os
import sys
from pathlib import Path
import math
import numpy as np
from PIL import Image

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gaussian_renderer import GaussianModel, FlameGaussianModel
from gaussian_renderer import render
from mesh_renderer import NVDiffRenderer
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix
from arguments import PipelineParams
from argparse import ArgumentParser

def test_render():
    print("1. Initializing...")
    point_path = "output/074/point_cloud/iteration_600000/point_cloud.ply"
    
    if not os.path.exists(point_path):
        print(f"Error: {point_path} not found")
        return

    # Load Model
    print("2. Loading Gaussian Model...")
    gaussians = FlameGaussianModel(3)
    gaussians.load_ply(point_path, has_target=False, motion_path=None, disable_fid=[])
    print(f"   Loaded {gaussians._xyz.shape[0]} points")
    print(f"   Active SH Degree: {gaussians.active_sh_degree}")
    print(f"   XYZ Min: {gaussians._xyz.detach().min(dim=0)[0].cpu().numpy()}")
    print(f"   XYZ Max: {gaussians._xyz.detach().max(dim=0)[0].cpu().numpy()}")
    print(f"   Opacity Mean: {gaussians.get_opacity.detach().mean().item()}")
    print(f"   Scale Mean: {gaussians.get_scaling.detach().mean().item()}")

    # Init Mesh Renderer
    print("3. Initializing NVDiffRenderer...")
    try:
        mesh_renderer = NVDiffRenderer(use_opengl=False)
        print("   NVDiffRenderer initialized")
    except Exception as e:
        print(f"   FAILED to init NVDiffRenderer: {e}")
        return

    # Setup Camera (Auto-centered)
    print("4. Setting up Camera...")
    xyz = gaussians._xyz.detach().cpu().numpy()
    center = xyz.mean(axis=0)
    radius = np.linalg.norm(xyz - center, axis=1).max()
    print(f"   Model Center: {center}")
    print(f"   Model Radius: {radius}")
    
    # Position camera to see the whole object
    # Move back by 2x radius along Z
    dist = radius * 2.0
    eye = center + np.array([0, 0, dist])
    look_at = center
    up = np.array([0, -1, 0]) # Flip Y for Gaussian Splatting usually? Or [0, 1, 0]? 
    # Try standard [0, 1, 0] first, but often these datasets are inverted Y.
    # Let's stick to [0, 1, 0] for UP, but if it's upside down we flip.
    
    print(f"   Camera Eye: {eye}")
    print(f"   Camera Target: {look_at}")

    width = 800
    height = 800
    fov_y = math.radians(45)
    fov_x = 2 * math.atan(math.tan(fov_y / 2) * (width / height))
    
    # LookAt matrix
    zaxis = (eye - look_at)
    zaxis = zaxis / np.linalg.norm(zaxis)
    xaxis = np.cross(up, zaxis)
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
    projection_matrix = getProjectionMatrix(znear=0.1, zfar=dist*10, fovX=fov_x, fovY=fov_y).transpose(0,1).cuda()
    full_proj_transform = (world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
    
    cam = MiniCam(width, height, fov_y, fov_x, 0.1, dist*10, world_view_transform, full_proj_transform, timestep=0)

    # Render
    print("5. Rendering...")
    try:
        # Pipeline Config
        class SimplePipelineConfig:
            def __init__(self):
                self.debug = False
                self.compute_cov3D_python = False
                self.convert_SHs_python = False
                
        pipeline_config = SimplePipelineConfig()
        background_color = torch.tensor([1.0, 1.0, 1.0]).cuda()
        
        # Splatting
        print("   Rendering Splats...")
        render_pkg = render(cam, gaussians, pipeline_config, background_color, scaling_modifier=1.0)
        rgb_splatting = render_pkg["render"].permute(1, 2, 0)
        print(f"   Splats rendered: {rgb_splatting.shape}")
        
        # Mesh
        print("   Rendering Mesh...")
        gaussians.select_mesh_by_timestep(0)
        mesh_color = torch.tensor([1.0, 1.0, 1.0, 0.5]).cuda()
        
        out_dict = mesh_renderer.render_from_camera(
            gaussians.verts, 
            gaussians.faces, 
            cam,
            face_colors=mesh_color[:3].to(gaussians.verts)[None, None, :].repeat(1, gaussians.face_center.shape[0], 1)
        )
        # Compositing
        print("   Compositing...")
        rgb_mesh = out_dict['rgba'].squeeze(0)[:, :, :3]
        alpha_mesh = out_dict['rgba'].squeeze(0)[:, :, 3:]
        
        # Composite mesh over splats
        m_opacity = 0.5
        final_image = rgb_mesh * alpha_mesh * m_opacity + rgb_splatting * (alpha_mesh * (1 - m_opacity) + (1 - alpha_mesh))
        
        final_image = torch.clamp(final_image, 0, 1)
        final_image = (final_image.detach().cpu().numpy() * 255).astype(np.uint8)
        
        # Save Image
        img = Image.fromarray(final_image)
        img.save("test_render_output.jpg")
        print("   Saved test_render_output.jpg")
        
        print("✅ SUCCESS! Rendering pipeline works.")
        
    except Exception as e:
        print(f"❌ RENDER FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_render()
