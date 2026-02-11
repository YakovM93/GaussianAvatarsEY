import os
import sys
import json
import time
import math
import io
import torch
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file, Response
from flask_cors import CORS
from PIL import Image
from argparse import ArgumentParser
from pathlib import Path
import base64
import cv2

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# Add GaussianAvatars root to path to resolve gaussian_renderer and flame_model
# sys.path.append("/home/yakov-m/GaussianAvatars")  # Not needed - using local modules

from gaussian_renderer import GaussianModel, FlameGaussianModel
from gaussian_renderer import render
from mesh_renderer import NVDiffRenderer
from scene.cameras import MiniCam
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from arguments import PipelineParams

app = Flask(__name__, 
            static_folder='web_viewer_static',
            template_folder='web_viewer_templates')
CORS(app)

from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation as R

# Global state
class SimplePipelineConfig:
    def __init__(self):
        self.debug = False
        self.compute_cov3D_python = False
        self.convert_SHs_python = False

class ViewerState:
    def __init__(self):
        self.gaussians = None
        self.mesh_renderer = None
        self.pipeline_config = SimplePipelineConfig()
        self.flame_param = {}
        self.mesh_color = torch.tensor([1.0, 1.0, 1.0, 0.5]).cuda()
        self.background_color = torch.tensor([1.0, 1.0, 1.0]).cuda()
        self.loaded = False
        
        # Timeline & Recording
        self.timestep = 0
        self.num_timesteps = 0
        self.keyframes = []
        self.all_frames = {}
        self.num_record_timeline = 0
        self.fps = 25
        self.keyframe_interval = 1
        self.cycles = 0
        
        # Camera Cache
        self.camera_cache = None
        
        # FLAME Control
        self.flame_control_enabled = False

state = ViewerState()

def init_gaussians(point_path, sh_degree=3):
    print(f"Initializing 3D Gaussians from {point_path}...")
    
    # Check for FLAME parameters
    if (Path(point_path).parent / "flame_param.npz").exists():
        print("Found flame_param.npz, using FlameGaussianModel")
        state.gaussians = FlameGaussianModel(sh_degree)
    else:
        print("Using standard GaussianModel")
        state.gaussians = GaussianModel(sh_degree)
    
    # Load PLY
    state.gaussians.load_ply(point_path, has_target=False, motion_path=None, disable_fid=[])
    
    # Initialize mesh renderer if binding exists (FLAME model)
    if state.gaussians.binding is not None:
        print("Initializing mesh renderer...")
        state.mesh_renderer = NVDiffRenderer(use_opengl=False)
        reset_flame_param()
        state.gaussians.select_mesh_by_timestep(0)
    
    # Calculate bounds
    xyz = state.gaussians._xyz.detach().cpu().numpy()
    state.center = xyz.mean(axis=0).tolist()
    state.radius = float(np.linalg.norm(xyz - np.array(state.center), axis=1).max())
    print(f"Model Center: {state.center}")
    print(f"Model Radius: {state.radius}")
    
    state.loaded = True
    print("Initialization complete!")

def reset_flame_param():
    if state.gaussians.binding is None:
        return
        
    state.flame_param = {
        'expr': torch.zeros(1, state.gaussians.n_expr).cuda(),
        'rotation': torch.zeros(1, 3).cuda(),
        'neck': torch.zeros(1, 3).cuda(),
        'jaw': torch.zeros(1, 3).cuda(),
        'eyes': torch.zeros(1, 6).cuda(),
        'translation': torch.zeros(1, 3).cuda(),
    }

@app.route('/')
def index():
    return render_template('viewer_server.html')

@app.route('/api/init_info')
def init_info():
    if not state.loaded:
        return jsonify({'error': 'Model not loaded'}), 500
        
    info = {
        'num_points': state.gaussians._xyz.shape[0],
        'has_flame': state.gaussians.binding is not None,
        'sh_degree': state.gaussians.active_sh_degree,
        'center': state.center,
        'radius': state.radius,
        'num_timesteps': state.gaussians.num_timesteps if state.gaussians.binding is not None else 0
    }
    
    if state.gaussians.binding is not None:
        state.num_timesteps = state.gaussians.num_timesteps
        
    return jsonify(info)

@app.route('/api/render', methods=['POST'])
def render_view():
    try:
        if not state.loaded:
            return jsonify({'error': 'Model not loaded'}), 500
            
        data = request.json
        
        t0 = time.time()
        t_flame = t0
        t_cam = t0
        t_render_splat = t0
        t_render_mesh = t0
        t_composite = t0
        
        # 1. Update FLAME parameters if provided
        # Check if control is enabled from payload or state
        # The payload might contain 'flame_control_enabled'
        if 'flame_control_enabled' in data:
            state.flame_control_enabled = data['flame_control_enabled']

        if state.gaussians.binding is not None:
            if state.flame_control_enabled and 'flame' in data:
                update_flame_params(data['flame'])
            else:
                # If manual control is disabled, ensure we are using the timeline mesh
                state.gaussians.select_mesh_by_timestep(state.timestep)
        
        t_flame = time.time()
            
        # 2. Setup Camera
        cam_params = data['camera']
        width = int(cam_params['width'])
        height = int(cam_params['height'])
        fov_y = math.radians(cam_params['fovy'])
        fov_x = 2 * math.atan(math.tan(fov_y / 2) * (width / height))
        
        # View Matrix
        # Three.js sends Column-Major OpenGL matrix (Y-up, -Z forward)
        # We reshape to (4,4) which gives us the Transposed matrix (Row-Major memory)
        view_matrix = np.array(cam_params['view_matrix']).reshape(4, 4)
        
        # Convert OpenGL -> OpenCV (Y-down, +Z forward)
        # This requires flipping Y and Z axes.
        # In the Transposed matrix (view_matrix), columns 1 and 2 correspond to Y and Z.
        view_matrix[:, 1] *= -1
        view_matrix[:, 2] *= -1
        
        world_view_transform = torch.tensor(view_matrix).float().cuda()
        
        # Projection Matrix
        znear = 0.1
        zfar = 100.0
        projection_matrix = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fov_x, fovY=fov_y).transpose(0,1).cuda()
        full_proj_transform = (world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
        
        cam = MiniCam(width, height, fov_y, fov_x, znear, zfar, world_view_transform, full_proj_transform, timestep=state.timestep)
        
        t_cam = time.time()
        t_render_splat = t_cam # Initialize in case skipped
        t_render_mesh = t_cam # Initialize in case skipped

        # 3. Render
        settings = data.get('settings', {})
        show_splatting = settings.get('show_splatting', True)
        show_mesh = settings.get('show_mesh', False)
        mesh_opacity = settings.get('mesh_opacity', 0.5)
        scale_modifier = settings.get('scale_modifier', 1.0)
        
        rgb_splatting = None
        rgb_mesh = None
        alpha_mesh = None
        
        with torch.no_grad():
            print(f"Rendering with: splatting={show_splatting}, mesh={show_mesh}, scale={scale_modifier}")
            if show_splatting:
                render_pkg = render(cam, state.gaussians, state.pipeline_config, state.background_color, scaling_modifier=scale_modifier)
                rgb_splatting = render_pkg["render"].permute(1, 2, 0) # C,H,W -> H,W,C
            
            t_render_splat = time.time()
            t_render_mesh = t_render_splat # Initialize in case skipped
                
            if show_mesh and state.mesh_renderer is not None:
                # Update mesh opacity
                state.mesh_color[3] = mesh_opacity
                
                # Render mesh
                out_dict = state.mesh_renderer.render_from_camera(
                    state.gaussians.verts, 
                    state.gaussians.faces, 
                    cam,
                    face_colors=state.mesh_color[:3].to(state.gaussians.verts)[None, None, :].repeat(1, state.gaussians.face_center.shape[0], 1)
                )
                rgba_mesh = out_dict['rgba'].squeeze(0) # H,W,4
                rgb_mesh = rgba_mesh[:, :, :3]
                alpha_mesh = rgba_mesh[:, :, 3:]
            
            t_render_mesh = time.time()
                
            # Compositing
            final_image = None
            
            if show_splatting and show_mesh and rgb_mesh is not None:
                m_opacity = state.mesh_color[3]
                final_image = rgb_mesh * alpha_mesh * m_opacity + rgb_splatting * (alpha_mesh * (1 - m_opacity) + (1 - alpha_mesh))
                
            elif show_splatting:
                final_image = rgb_splatting
            elif show_mesh and rgb_mesh is not None:
                final_image = rgb_mesh * alpha_mesh + state.background_color * (1 - alpha_mesh)
            else:
                final_image = state.background_color.expand(height, width, 3)
                
            # Clamp and convert to byte on GPU to save bandwidth
            final_image = torch.clamp(final_image, 0, 1)
            # Convert to BGR for OpenCV (on GPU)
            # final_image is H,W,3 (RGB)
            # We need BGR
            final_image = final_image[..., [2, 1, 0]]
            
            final_image = (final_image * 255).byte()
            
            # Transfer to CPU
            final_image_np = final_image.detach().cpu().numpy()
            
            # print(f"Final image shape: {final_image_np.shape}, dtype: {final_image_np.dtype}")

            # Encode to JPEG
            t_composite = time.time()
            
            # OpenCV Encoding
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            result, encimg = cv2.imencode('.jpg', final_image_np, encode_param)
            
            if result:
                buffer = io.BytesIO(encimg.tobytes())
            else:
                print("Error encoding image")
                return jsonify({'error': 'Encoding failed'}), 500

            t_encode = time.time()
            
            # Performance Logging
            total_time = (t_encode - t0) * 1000
            t_flame_ms = (t_flame - t0) * 1000
            t_cam_ms = (t_cam - t_flame) * 1000
            t_render_splat_ms = (t_render_splat - t_cam) * 1000
            t_render_mesh_ms = (t_render_mesh - t_render_splat) * 1000
            t_composite_ms = (t_composite - t_render_mesh) * 1000
            t_encode_ms = (t_encode - t_composite) * 1000
            
            perf_log = f"[PERF] Total: {total_time:.2f}ms | Flame: {t_flame_ms:.2f}ms | Cam: {t_cam_ms:.2f}ms | Splat: {t_render_splat_ms:.2f}ms | Mesh: {t_render_mesh_ms:.2f}ms | Comp: {t_composite_ms:.2f}ms | Enc: {t_encode_ms:.2f}ms"
            print(perf_log)
            # with open("server_performance.log", "a") as f:
            #     f.write(perf_log + "\n")
                
            # print(f"Image encoded, size: {buffer.getbuffer().nbytes} bytes")
            return send_file(buffer, mimetype='image/jpeg')
            
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        print(f"ERROR in render_view: {err_msg}")
        with open("server_error.log", "w") as f:
            f.write(err_msg)
        return jsonify({'error': str(e)}), 500

        
@app.route('/api/set_timestep', methods=['POST'])
def set_timestep():
    data = request.json
    state.timestep = data.get('timestep', 0)
    if state.gaussians.binding is not None:
        state.gaussians.select_mesh_by_timestep(state.timestep)
    return jsonify({'success': True, 'timestep': state.timestep})

@app.route('/api/set_colors', methods=['POST'])
def set_colors():
    data = request.json
    if 'mesh_color' in data:
        state.mesh_color = torch.tensor(data['mesh_color']).cuda()
    if 'background_color' in data:
        state.background_color = torch.tensor(data['background_color']).cuda()
    return jsonify({'success': True})

@app.route('/api/set_flame_control', methods=['POST'])
def set_flame_control():
    data = request.json
    state.flame_control_enabled = data.get('enabled', False)
    if not state.flame_control_enabled and state.gaussians.binding is not None:
        state.gaussians.select_mesh_by_timestep(state.timestep)
    return jsonify({'success': True, 'enabled': state.flame_control_enabled})

@app.route('/api/recording_settings', methods=['POST'])
def set_recording_settings():
    data = request.json
    if 'cycles' in data:
        state.cycles = int(data['cycles'])
    if 'interval' in data:
        state.keyframe_interval = int(data['interval'])
        # Update all keyframes interval? local_viewer does:
        # for keyframe in self.keyframes: keyframe['interval'] = self.cfg.fps*self.keyframe_interval
        for k in state.keyframes:
            k['interval'] = state.fps * state.keyframe_interval
            
    update_record_timeline(state.cycles)
    return jsonify({'success': True, 'cycles': state.cycles, 'interval': state.keyframe_interval})

@app.route('/api/get_record_frame', methods=['POST'])
def get_record_frame():
    data = request.json
    timestep = data.get('timestep')
    
    if timestep is None:
        return jsonify({'error': 'Timestep required'}), 400
        
    if timestep < 0 or timestep >= state.num_record_timeline:
        return jsonify({'error': 'Timestep out of range'}), 400
        
    # Get interpolated state
    if not state.all_frames:
        return jsonify({'error': 'No frames available'}), 400
        
    state_dict = {k: state.all_frames[k][timestep] for k in state.all_frames}
    w2c, fovy = apply_state_dict(state_dict)
    
    # Convert w2c (OpenCV) to View Matrix (OpenGL) for Three.js
    # w2c is the view matrix in OpenCV convention (Y-down, +Z forward)
    # Three.js expects OpenGL convention (Y-up, -Z forward)
    # We need to flip Y and Z columns of the view matrix
    
    view_matrix = w2c.copy()
    view_matrix[:, 1] *= -1
    view_matrix[:, 2] *= -1
    
    # Transpose to Column-Major for Three.js?
    # No, Three.js setMatrixWorld expects row-major if using .fromArray() on a standard array?
    # Wait, Three.js matrices are column-major in memory. .elements is column-major.
    # But when we send it to the client, we usually send it as a flat array.
    # The client-side code: 
    # const viewMatrix = new THREE.Matrix4();
    # viewMatrix.fromArray(data.view_matrix);
    # camera.matrixWorldInverse.copy(viewMatrix);
    # camera.matrixWorld.copy(viewMatrix.invert());
    
    # So we should send it in the format Three.js expects.
    # If we send a flat array, it fills column-major.
    # So we should flatten the transpose? Or flatten the matrix as is?
    # Numpy is row-major. Flattening it gives row-major order.
    # If Three.js reads column-major, we should transpose before flattening?
    # Let's check how we received it:
    # view_matrix = np.array(cam_params['view_matrix']).reshape(4, 4)
    # This assumed the input was column-major (Three.js default) but reshaped as row-major?
    # Actually, if Three.js sends .elements, it is column-major.
    # If we reshape(4,4) in numpy (row-major), we get the TRANSPOSE of the matrix if we just fill it.
    # So view_matrix in render_view was actually the Transpose of the OpenGL View Matrix.
    # Which is fine, because we then did:
    # view_matrix[:, 1] *= -1 ...
    # Wait, if it was transposed, then columns are rows.
    # This is getting confusing.
    
    # Let's stick to what we know works or what local_viewer does.
    # local_viewer doesn't send to Three.js.
    
    # Let's assume we send back what we received, but interpolated.
    # We constructed w2c from the interpolated state.
    # w2c is a 4x4 matrix.
    
    # We need to convert w2c (OpenCV) -> OpenGL View Matrix
    view_matrix_opengl = w2c.copy()
    view_matrix_opengl[:, 1] *= -1
    view_matrix_opengl[:, 2] *= -1
    
    # Now we have the OpenGL View Matrix (Row-Major in numpy).
    # Three.js .fromArray() expects Column-Major.
    # So we should flatten the TRANSPOSE.
    
    view_matrix_flat = view_matrix_opengl.T.flatten().tolist()
    
    return jsonify({
        'view_matrix': view_matrix_flat,
        'fovy': float(fovy)
    })

@app.route('/api/keyframes', methods=['GET', 'POST', 'DELETE'])
def handle_keyframes():
    if request.method == 'GET':
        # Return simplified list for UI
        return jsonify({'keyframes': [{'interval': k['interval']} for k in state.keyframes]})
    
    elif request.method == 'POST':
        data = request.json
        action = data.get('action')
        
        if action == 'add':
            # Add keyframe at current camera pose
            # We need the camera pose from the client!
            cam_params = data.get('camera')
            if not cam_params:
                return jsonify({'error': 'Camera params required'}), 400
                
            state_dict = get_state_dict(cam_params)
            
            idx = data.get('index', len(state.keyframes))
            state.keyframes.insert(idx, state_dict)
            update_record_timeline(state.cycles)
            return jsonify({'success': True, 'index': idx})
            
        elif action == 'update':
            idx = data.get('index')
            cam_params = data.get('camera')
            if idx is None or not cam_params:
                return jsonify({'error': 'Index and Camera params required'}), 400
                
            state_dict = get_state_dict(cam_params)
            if 0 <= idx < len(state.keyframes):
                state.keyframes[idx] = state_dict
                update_record_timeline(state.cycles)
                return jsonify({'success': True})
            else:
                return jsonify({'error': 'Invalid index'}), 400
                
    elif request.method == 'DELETE':
        data = request.json
        idx = data.get('index')
        if idx is not None and 0 <= idx < len(state.keyframes):
            state.keyframes.pop(idx)
            update_record_timeline(state.cycles)
            return jsonify({'success': True})
        return jsonify({'error': 'Invalid index'}), 400

@app.route('/api/export_trajectory', methods=['POST'])
def export_trajectory_endpoint():
    # Run in background? For now, run synchronously (might block)
    # Ideally use a thread
    import threading
    t = threading.Thread(target=export_trajectory_task)
    t.start()
    return jsonify({'success': True, 'message': 'Export started'})

@app.route('/api/cache_camera', methods=['POST'])
def cache_camera():
    data = request.json
    state.camera_cache = data.get('camera')
    return jsonify({'success': True})

@app.route('/api/reset_camera', methods=['POST'])
def reset_camera_endpoint():
    # Just return success, client handles reset logic or we return cached
    return jsonify({'success': True, 'camera': state.camera_cache})

@app.route('/api/save_image', methods=['POST'])
def save_image():
    # We need to render the current view and save it
    # We can reuse the render logic or just capture what's current if we had a buffer
    # But since we are stateless-ish, we need the camera params again or use the last rendered?
    # Better to ask client to send params or just use the last state if we cache it?
    # The client should send the params to be sure.
    
    data = request.json
    cam_params = data.get('camera')
    if not cam_params:
        return jsonify({'error': 'Camera params required'}), 400
        
    # Setup Camera (Copy-paste from render_view or refactor? Let's refactor slightly or just duplicate for safety)
    width = int(cam_params['width'])
    height = int(cam_params['height'])
    fov_y = math.radians(cam_params['fovy'])
    fov_x = 2 * math.atan(math.tan(fov_y / 2) * (width / height))
    
    view_matrix = np.array(cam_params['view_matrix']).reshape(4, 4)
    view_matrix[:, 1] *= -1
    view_matrix[:, 2] *= -1
    world_view_transform = torch.tensor(view_matrix).float().cuda()
    
    znear = 0.1
    zfar = 100.0
    projection_matrix = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fov_x, fovY=fov_y).transpose(0,1).cuda()
    full_proj_transform = (world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
    
    cam = MiniCam(width, height, fov_y, fov_x, znear, zfar, world_view_transform, full_proj_transform, timestep=state.timestep)
    
    # Render
    with torch.no_grad():
        # Use current settings from state if possible, or defaults
        # We'll assume splatting + mesh if enabled
        # Ideally client sends settings too.
        # Let's assume standard full render for "Save Image"
        
        rgb_splatting = render(cam, state.gaussians, state.pipeline_config, state.background_color)["render"].permute(1, 2, 0)
        
        final_image = rgb_splatting
        
        if state.mesh_renderer is not None:
             out_dict = state.mesh_renderer.render_from_camera(
                state.gaussians.verts, 
                state.gaussians.faces, 
                cam,
                face_colors=state.mesh_color[:3].to(state.gaussians.verts)[None, None, :].repeat(1, state.gaussians.face_center.shape[0], 1)
            )
             rgba_mesh = out_dict['rgba'].squeeze(0)
             rgb_mesh = rgba_mesh[:, :, :3]
             alpha_mesh = rgba_mesh[:, :, 3:]
             
             # Composite
             m_opacity = state.mesh_color[3]
             final_image = rgb_mesh * alpha_mesh * m_opacity + rgb_splatting * (alpha_mesh * (1 - m_opacity) + (1 - alpha_mesh))

        final_image = torch.clamp(final_image, 0, 1)
        final_image = (final_image.detach().cpu().numpy() * 255).astype(np.uint8)
        
        timestamp = f"{time.strftime('%Y-%m-%d_%H-%M-%S')}"
        save_folder = Path("viewer_output")
        if not save_folder.exists():
            save_folder.mkdir(parents=True)
            
        path = save_folder / f"{timestamp}_{state.timestep}.png"
        Image.fromarray(final_image).save(path)
        print(f"Saved image to {path}")
        
    return jsonify({'success': True, 'path': str(path)})

def update_flame_params(params):
    if state.gaussians.binding is None:
        return
        
    # params is a dict from client
    # Need to map to tensors
    
    # Pose: neck, jaw, eyes (x, y, z)
    if 'neck' in params:
        state.flame_param['neck'][0] = torch.tensor(params['neck']).cuda()
    if 'jaw' in params:
        state.flame_param['jaw'][0] = torch.tensor(params['jaw']).cuda()
    if 'eyes' in params:
        # Client sends left/right eye or combined? local_viewer has one slider for both?
        # local_viewer: self.flame_param[joint][0, axis_idx] = app_data
        # eyes is 6 dims (3 for left, 3 for right)
        # We'll assume client sends 3 dims and we apply to both or 6 dims
        p = params['eyes']
        if len(p) == 3:
            state.flame_param['eyes'][0, :3] = torch.tensor(p).cuda()
            state.flame_param['eyes'][0, 3:] = torch.tensor(p).cuda()
        else:
            state.flame_param['eyes'][0] = torch.tensor(p).cuda()
            
    # Expressions
    if 'expr' in params:
        # Client sends list of values
        expr_vals = params['expr']
        for i, val in enumerate(expr_vals):
            if i < state.gaussians.n_expr:
                state.flame_param['expr'][0, i] = val
                
    # Update mesh
    state.gaussians.update_mesh_by_param_dict(state.flame_param)


# --- Helper Functions (Ported from local_viewer.py) ---

def update_record_timeline(cycles=0):
    if cycles == 0:
        if len(state.keyframes) > 1:
            state.num_record_timeline = sum([keyframe['interval'] for keyframe in state.keyframes[:-1]])
        else:
            state.num_record_timeline = 0
    else:
        state.num_record_timeline = sum([keyframe['interval'] for keyframe in state.keyframes]) * cycles

    if len(state.keyframes) <= 0:
        state.all_frames = {}
        return
    else:
        k_x = []
        keyframes = state.keyframes.copy()
        if cycles > 0:
            # pad a cycle at the beginning and the end to ensure smooth transition
            keyframes = state.keyframes * (cycles + 2)
            t_couter = -sum([keyframe['interval'] for keyframe in state.keyframes])
        else:
            t_couter = 0

        for keyframe in keyframes:
            k_x.append(t_couter)
            t_couter += keyframe['interval']
        
        if state.num_record_timeline > 0:
            x = np.arange(state.num_record_timeline)
            state.all_frames = {}

            if len(keyframes) <= 1:
                for k in keyframes[0]:
                    k_y = np.concatenate([np.array(keyframe[k])[None] for keyframe in keyframes], axis=0)
                    state.all_frames[k] = np.tile(k_y, (state.num_record_timeline, 1))
            else:
                kind = 'linear' if len(keyframes) <= 3 else 'cubic'
            
                for k in keyframes[0]:
                    if k == 'interval':
                        continue
                    k_y = np.concatenate([np.array(keyframe[k])[None] for keyframe in keyframes], axis=0)
                  
                    interp_funcs = [interp1d(k_x, k_y[:, i], kind=kind, fill_value='extrapolate') for i in range(k_y.shape[1])]

                    y = np.array([interp_func(x) for interp_func in interp_funcs]).transpose(1, 0)
                    state.all_frames[k] = y

def get_state_dict(cam_params):
    # Convert view matrix to rotation quaternion and look_at
    # This is a bit complex because we receive the view matrix, but local_viewer uses rot/look_at/radius
    # For simplicity, we will store the raw view matrix components or convert them.
    # local_viewer stores: rot (quat), look_at, radius, fovy, interval
    
    # Extract camera pose from view matrix
    view_matrix = np.array(cam_params['view_matrix']).reshape(4, 4)
    # Convert OpenGL -> OpenCV (Y-down, +Z forward)
    view_matrix[:, 1] *= -1
    view_matrix[:, 2] *= -1
    
    w2c = view_matrix
    c2w = np.linalg.inv(w2c)
    
    # Extract rotation
    rot_matrix = c2w[:3, :3]
    r = R.from_matrix(rot_matrix)
    rot_quat = r.as_quat()
    
    # Extract translation (camera center)
    cam_center = c2w[:3, 3]
    
    # Calculate look_at and radius
    # We assume looking at the center of the scene or a specific point
    # For now, let's assume looking at (0,0,0) or use the forward vector to estimate
    # local_viewer logic: self.cam.look_at = ...
    # We can try to reverse engineer look_at from c2w if we assume a radius
    # But it's easier to just store c2w and fovy if we were writing our own renderer.
    # However, to be compatible with local_viewer's interpolation, we should stick to its parameterization if possible.
    # Or we can just interpolate the c2w matrix components (translation + rotation quaternion).
    
    # Let's stick to local_viewer's parameterization for best compatibility with its interpolation logic.
    # It uses: rot (camera rotation), look_at (target), radius (distance), fovy.
    # We can derive these if we assume look_at is fixed or we can estimate it.
    # Actually, local_viewer's camera is an OrbitCamera.
    # If we want to support free flying, we might need to change this.
    # But for now, let's assume we are using the OrbitControls from the client.
    # The client sends us the view matrix.
    
    # Let's simplify: We will interpolate Translation and Rotation directly.
    # We will ignore 'radius' and 'look_at' for the interpolation if we just want to replay the camera path.
    # But wait, local_viewer uses 'rot' which is the rotation of the camera? Or the rotation of the orbit?
    # "self.cam.rot = R.from_quat(state_dict['rot'])"
    # In Mini3DViewer, self.cam is usually an OrbitCamera.
    
    # Alternative: Just store the 4x4 c2w matrix and interpolate that (decompose to T + R).
    # This is more robust.
    
    return {
        'rot': rot_quat,
        'trans': cam_center,
        'fovy': np.array([cam_params['fovy']]).astype(np.float32),
        'interval': state.fps * state.keyframe_interval,
    }

def apply_state_dict(state_dict):
    # This function returns the camera parameters for a given state
    # It does NOT set the global camera because the web viewer is stateless per request (mostly).
    # But for rendering the trajectory, we need to generate the view matrix.
    
    rot = R.from_quat(state_dict['rot']).as_matrix()
    trans = state_dict['trans']
    
    # Reconstruct C2W
    c2w = np.eye(4)
    c2w[:3, :3] = rot
    c2w[:3, 3] = trans
    
    # Convert to W2C (View Matrix)
    w2c = np.linalg.inv(c2w)
    
    # Convert OpenCV -> OpenGL (for Three.js compatibility if we were sending it back, 
    # but here we use it for rendering which expects OpenCV convention in our render_view logic?
    # Wait, render_view receives OpenGL from Three.js and converts to OpenCV.
    # So if we want to use this for rendering, we should keep it in OpenCV or convert as needed.
    # The 'render' function takes 'world_view_transform' which is W2C.
    
    return w2c, state_dict['fovy'].item()

def export_trajectory_task():
    # This runs the export process
    if state.num_record_timeline <= 0:
        return
    
    timestamp = f"{time.strftime('%Y-%m-%d_%H-%M-%S')}"
    save_folder = Path("viewer_output") / timestamp
    if not save_folder.exists():
        save_folder.mkdir(parents=True)
        
    traj_dict = {'frames': []}
    
    print(f"Starting trajectory export to {save_folder}...")
    
    timestep_indices = []
    camera_indices = []
    
    for i in range(state.num_record_timeline):
        # Get interpolated state
        state_dict = {k: state.all_frames[k][i] for k in state.all_frames}
        w2c, fovy = apply_state_dict(state_dict)
        
        # Setup Camera
        width = 1024 
        height = 1024
        
        fov_y = math.radians(fovy)
        fov_x = 2 * math.atan(math.tan(fov_y / 2) * (width / height))
        
        world_view_transform = torch.tensor(w2c).float().cuda()
        
        znear = 0.1
        zfar = 100.0
        projection_matrix = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fov_x, fovY=fov_y).transpose(0,1).cuda()
        full_proj_transform = (world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
        
        current_timestep = state.timestep
        if state.gaussians.binding is not None:
             state.gaussians.select_mesh_by_timestep(current_timestep)
        
        cam = MiniCam(width, height, fov_y, fov_x, znear, zfar, world_view_transform, full_proj_transform, timestep=current_timestep)
        
        # Render
        with torch.no_grad():
            render_pkg = render(cam, state.gaussians, state.pipeline_config, state.background_color)
            rgb_splatting = render_pkg["render"].permute(1, 2, 0)
            
            final_image = rgb_splatting
            
            # Mesh
            if state.mesh_renderer is not None:
                # Render mesh (assuming default opacity 0.5 for export or use state)
                state.mesh_color[3] = 0.5 
                out_dict = state.mesh_renderer.render_from_camera(
                    state.gaussians.verts, 
                    state.gaussians.faces, 
                    cam,
                    face_colors=state.mesh_color[:3].to(state.gaussians.verts)[None, None, :].repeat(1, state.gaussians.face_center.shape[0], 1)
                )
                rgba_mesh = out_dict['rgba'].squeeze(0)
                rgb_mesh = rgba_mesh[:, :, :3]
                alpha_mesh = rgba_mesh[:, :, 3:]
                
                m_opacity = state.mesh_color[3]
                final_image = rgb_mesh * alpha_mesh * m_opacity + rgb_splatting * (alpha_mesh * (1 - m_opacity) + (1 - alpha_mesh))

            final_image = torch.clamp(final_image, 0, 1)
            final_image = (final_image.detach().cpu().numpy() * 255).astype(np.uint8)
            
            # Save Image
            path = save_folder / f"{i:05d}.png"
            Image.fromarray(final_image).save(path)
            
            # Metadata
            cx = width / 2
            cy = height / 2
            fl_y = height / (2 * math.tan(fov_y / 2))
            fl_x = width / (2 * math.tan(fov_x / 2))
            
            c2w = np.linalg.inv(w2c)
            # Convert back to OpenCV for JSON? local_viewer does:
            # c2w = self.cam.pose.copy() # opencv
            # c2w[:, [1, 2]] *= -1 # opencv to opengl
            # But here w2c is what we used for rendering.
            # Let's just save the c2w we have (which is OpenCV convention if we didn't flip it yet? Wait.)
            # In get_state_dict we did: view_matrix[:, 1] *= -1; view_matrix[:, 2] *= -1 (OpenGL -> OpenCV)
            # So w2c is OpenCV. c2w is OpenCV.
            # local_viewer saves "transform_matrix": c2w.tolist() where c2w is modified to be OpenGL-ish?
            # "c2w[:, [1, 2]] *= -1 # opencv to opengl"
            # So we should flip it back to OpenGL for the JSON if that's what is expected.
            
            c2w_opengl = c2w.copy()
            c2w_opengl[:, 1] *= -1
            c2w_opengl[:, 2] *= -1
            
            frame = {
                "cx": cx,
                "cy": cy,
                "fl_x": fl_x,
                "fl_y": fl_y,
                "h": height,
                "w": width,
                "camera_angle_x": fov_x,
                "camera_angle_y": fov_y,
                "transform_matrix": c2w_opengl.tolist(),
                'timestep_index': current_timestep,
                'camera_indx': i,
            }
            traj_dict['frames'].append(frame)
            timestep_indices.append(current_timestep)
            camera_indices.append(i)
            
    traj_dict['timestep_indices'] = sorted(list(set(timestep_indices)))
    traj_dict['camera_indices'] = sorted(list(set(camera_indices)))
    
    path = save_folder / f"trajectory.json"
    print(f"Saving trajectory to {path}")
    with open(path, 'w') as f:
        json.dump(traj_dict, f, indent=4)

    print("Trajectory export complete.")


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--point-path', '-m', required=True, type=str)
    parser.add_argument('--port', type=int, default=7000)
    parser.add_argument('--https', action='store_true', help='Enable HTTPS')
    parser.add_argument('--sh_degree', type=int, default=3)
    args = parser.parse_args()
    
    init_gaussians(args.point_path, args.sh_degree)
    
    print(f"Starting server on port {args.port}...")
    if args.https:
        import ssl
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain('cert.pem', 'key.pem')
        print(f'Starting HTTPS server on port {args.port}...')
        app.run(host='0.0.0.0', port=args.port, debug=False, threaded=True, ssl_context=context)
    else:
        app.run(host='0.0.0.0', port=args.port, debug=False, threaded=True)
